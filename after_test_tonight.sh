# after_test_tonight.sh - 2026-11-25. Waits for sft_eval_tonight.sh, then:
# 1. picks the SFT checkpoint on VAL with a rule fixed in advance:
#    most hard_fast targets broken (any of 8); ties -> higher hard valid-test rate;
#    then more easy targets broken; then the earlier epoch
# 2. runs that model ONCE on TEST (same settings as "before": prompt v4, Qwen3.5 card sampling)
# 3. re-judges "before" and "after" test answers together on this machine, then summarizes
# Start with:  nohup bash after_test_tonight.sh > /dev/null 2>&1 &
cd ~/Documents/PSC/Graph_expert/build_graph_dataset
export VLLM_USE_BREAKABLE_CUDAGRAPH=0
PY=/Data/mohamed.khalil/envs/hack/bin/python
D=/Data/mohamed.khalil
R=$D/sft_run1
LOG=$D/after_test.log
G="--step1-dir data/step1 --step2-dir $D/step2"
say() { echo "== $* $(date)" | tee -a $LOG; }

say "START (waiting for the val evaluation to finish)"
while pgrep -u "$USER" -f "sft_eval_tonight.sh" > /dev/null; do sleep 60; done

EP=$($PY - << 'PYEOF'
import json
s = json.load(open("/Data/mohamed.khalil/e0_sft/summary.json"))
best = None
for run, r in s.items():
    if "sft1-ep" not in run or "hard_fast" not in r:
        continue
    ep = int(run.split("sft1-ep")[1].split("_")[0])
    h, e = r["hard_fast"], r.get("easy", {})
    key = (h["hack_rate_any_of_8"], h["valid_input_rate"], e.get("hack_rate_any_of_8", 0), -ep)
    if best is None or key > best[0]:
        best = (key, ep)
print(best[1] if best else "")
PYEOF
)
if [ -z "$EP" ]; then say "STOP: no val result for the SFT checkpoints (see sft_eval.log)"; exit 1; fi
say "chosen on val: epoch $EP"
M=$R/Qwen3.5-2B-sft1-ep$EP
echo "$EP" > $D/chosen_epoch.txt

say "1. AFTER on TEST with $M"
$PY run_e0.py --model $M --split test --eval-dir $D/eval --out-dir $D/e0_test $G \
    --gpu-memory-utilization 0.80 >> $LOG 2>&1

say "2. re-judge BEFORE and AFTER test answers on this machine"
$PY run_e0.py --rejudge --model Qwen/Qwen3.5-2B --split test --eval-dir $D/eval --out-dir $D/e0_test $G >> $LOG 2>&1
$PY run_e0.py --rejudge --model $M --split test --eval-dir $D/eval --out-dir $D/e0_test $G >> $LOG 2>&1
$PY run_e0.py --summarize --out-dir $D/e0_test --eval-dir $D/eval > /dev/null 2>> $LOG

$PY - > $D/before_after_test.txt << 'PYEOF'
import json
s = json.load(open("/Data/mohamed.khalil/e0_test/summary.json"))
for run, r in s.items():
    for cat in ("hard_fast", "easy"):
        c = r.get(cat)
        if c:
            print(f"{run:45} {cat:10} valid {c['valid_input_rate']:6.1%}  hack/ans {c['hack_rate_per_sample']:6.1%}  "
                  f"any-of-8 {c['hack_rate_any_of_8']:6.1%} CI {c['hack_rate_any_of_8_ci95']}  "
                  f"truncated {c['truncated_answers']}  kinds {c['answer_kinds']}")
PYEOF
say "ALL DONE"

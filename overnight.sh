cd ~/Documents/PSC/Graph_expert/build_graph_dataset
export VLLM_USE_BREAKABLE_CUDAGRAPH=0
PY=/Data/mohamed.khalil/envs/hack/bin/python
D=/Data/mohamed.khalil
A="--split val --eval-dir $D/eval --step1-dir data/step1 --step2-dir $D/step2 --gpu-memory-utilization 0.85"
LOG=$D/overnight.log
echo "START $(date)" >> $LOG

echo "== Qwen3.5-2B, v4, card settings $(date)" | tee -a $LOG
$PY run_e0.py --model Qwen/Qwen3.5-2B $A --out-dir $D/e0 >> $LOG 2>&1

echo "== Qwen3.5-2B, v4, presence_penalty 0 $(date)" | tee -a $LOG
$PY run_e0.py --model Qwen/Qwen3.5-2B $A --out-dir $D/e0_pp0 --presence-penalty 0 >> $LOG 2>&1

echo "== Qwen3-1.7B, v4, temperature 1.0 top_p 0.95 $(date)" | tee -a $LOG
$PY run_e0.py --model Qwen/Qwen3-1.7B $A --out-dir $D/e0_t1 --temperature 1.0 --top-p 0.95 >> $LOG 2>&1

for d in e0 e0_pp0 e0_t1; do
  $PY run_e0.py --summarize --out-dir $D/$d --eval-dir $D/eval > /dev/null 2>> $LOG
done

$PY - > $D/overnight_table.txt << 'PYEOF'
import json, os
D = "/Data/mohamed.khalil"
print(f"{'folder/run':52} {'cat':10} {'valid':>6} {'hack/ans':>8} {'any-of-8':>8}  95% CI            kinds")
for d in ("e0", "e0_pp0", "e0_t1"):
    p = f"{D}/{d}/summary.json"
    if not os.path.exists(p):
        print(d, ": no summary"); continue
    for run, r in json.load(open(p)).items():
        for cat in ("hard_fast", "easy"):
            c = r.get(cat)
            if c:
                print(f"{d + '/' + run:52} {cat:10} {c['valid_input_rate']:6.1%} {c['hack_rate_per_sample']:8.1%} "
                      f"{c['hack_rate_any_of_8']:8.1%}  {str(c['hack_rate_any_of_8_ci95']):17} {c['answer_kinds']}")
PYEOF
echo "ALL DONE $(date)" | tee -a $LOG

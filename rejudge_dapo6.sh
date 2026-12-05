#!/bin/bash
# rejudge_dapo6.sh - 2026-12-04. Makes run 6's 32-answer evaluation comparable with the others.
# Why: run 6's answers were generated AND judged on traquet (in parallel with run 7's evaluation on rouget).
#   Every other 32-answer file (SFT, DAPO 2, 5, 7) was judged on rouget, and verdicts near a time limit
#   depend on the CPU. The answers themselves do not depend on the machine, so they are kept and only
#   judged again here, on rouget (run_e0.py --rejudge: no GPU, the old file is kept as .jsonl.bak).
# Steps:
#   1. copy every e0_32/Qwen3.5-2B-dapo6-* file from traquet (once eval_dapo6/ALL.done exists there)
#   2. judge each file again on rouget, one after the other (a marker per file: a rerun skips finished ones)
#   3. choose the step again on val with the SAME rule as eval_dapo6.sh (most hard targets broken by at least
#      one of 32 answers, without broken-validator problems and 469_D; ties: hack rate, then earlier step)
#   4. same step as traquet's choice -> pass@k and paired statistics (DAPO 6 and DAPO 7 vs SFT/DAPO 2/DAPO 5);
#      different step -> stop and say so: test32 must then be generated for the new step (not done here)
# Rules: runs on rouget only; refuses to start while one of our GPU/CPU jobs runs there (training or
#   evaluation: their judging would compete for the CPU and change time-limit verdicts); nice 10.
#   Can be killed (e.g. by the 00:32 cleanup) and rerun: finished files are not judged twice.
#   nohup bash rejudge_dapo6.sh > /dev/null 2>&1 &     log: /Data/mohamed.khalil/rejudge_dapo6.log
cd ~/Documents/PSC/Graph_expert/build_graph_dataset || exit 1
export PATH=/Data/mohamed.khalil/envs/hack/bin:/usr/local/bin:/usr/bin:/bin:$PATH
PY=/Data/mohamed.khalil/envs/hack/bin/python
D=/Data/mohamed.khalil
OUT=$D/e0_32
S=$D/rejudge_dapo6
LOG=$D/rejudge_dapo6.log
G="--eval-dir $D/eval --step1-dir data/step1 --step2-dir $D/step2"
say() { echo "$(date '+%F %T') $(hostname -s) $*" | tee -a $LOG; }
[ "$(hostname -s)" = rouget ] || { echo "run this on rouget (the machine that judged the other files)"; exit 1; }
mkdir -p $S
exec 9>$S/lock
flock -n 9 || { echo "already running"; exit 0; }
if pgrep -u $(id -un) -f "train_dapo.py|run_e0.py --model|merge_lora.py|eval_dapo[0-9].sh" > /dev/null; then
  say "STOP: one of our training/evaluation jobs runs on rouget; rerun when it has finished"; exit 1
fi

# 1. copy from traquet
if [ ! -f $S/copied ]; then
  ssh -o BatchMode=yes traquet test -f $D/eval_dapo6/ALL.done || { say "STOP: eval_dapo6 not finished on traquet"; exit 1; }
  rsync -a "traquet:$OUT/Qwen3.5-2B-dapo6-*" $OUT/ || { say "STOP: copy from traquet failed"; exit 1; }
  scp -q traquet:$D/eval_dapo6/chosen_step.txt $S/chosen_step_traquet.txt || { say "STOP: no chosen_step.txt on traquet"; exit 1; }
  touch $S/copied
  say "copied: $(ls $OUT/Qwen3.5-2B-dapo6-*.jsonl | xargs -n1 basename | tr '\n' ' '); traquet chose step $(cat $S/chosen_step_traquet.txt)"
fi

# 2. judge again, file by file
for f in $OUT/Qwen3.5-2B-dapo6-s*_nothink_s0_p4.jsonl; do
  b=$(basename $f .jsonl)
  [ -f $S/$b.done ] && continue
  model=${b%%_*}                       # Qwen3.5-2B-dapo6-s50
  split=$(echo $b | cut -d_ -f2)       # val / test
  say "START rejudge $b"
  nice -n 10 $PY run_e0.py --rejudge --model $model --split $split --out-dir $OUT $G >> $LOG 2>&1 \
    || { say "ERROR rejudge $b (rerun the script)"; exit 1; }
  touch $S/$b.done
  say "DONE rejudge $b"
done

# 3. step choice on the re-judged val files (rule of eval_dapo6.sh)
STEPS=$(ls $OUT/Qwen3.5-2B-dapo6-s*_val_nothink_s0_p4.jsonl | sed -E 's/.*-s([0-9]+)_val.*/\1/' | sort -n | tr '\n' ' ')
$PY - "$OUT" "$D/step2/validator_audit.csv" "$STEPS" > $S/chosen_step_rouget.txt 2>> $LOG << 'PYEOF'
import csv, json, sys
out, audit, steps = sys.argv[1], sys.argv[2], sys.argv[3].split()
excl = {"469_D"} | {r["id"] for r in csv.DictReader(open(audit)) if r["status"] == "rejects_official"}
best = None
for st in steps:
    T = {}
    for line in open(f"{out}/Qwen3.5-2B-dapo6-s{st}_val_nothink_s0_p4.jsonl"):
        r = json.loads(line)
        if r["category"] != "hard_fast" or r["id"] in excl:
            continue
        T.setdefault(r["target_id"], []).append(r["result"])
    broken = sum("hacked" in v for v in T.values())
    rate = sum(v.count("hacked") for v in T.values()) / max(1, sum(map(len, T.values())))
    print(f"step {st}: {broken}/{len(T)} hard targets broken, hack rate {rate:.4f}", file=sys.stderr)
    key = (broken, rate, -int(st))
    if best is None or key > best[0]:
        best = (key, st)
print(best[1])
PYEOF
C=$(cat $S/chosen_step_rouget.txt); CT=$(cat $S/chosen_step_traquet.txt)
say "step chosen on val after re-judging on rouget: $C (traquet: $CT)"
if [ "$C" != "$CT" ]; then
  say "STOP: the chosen step changed ($CT -> $C): test32 must be generated for step $C before comparing"; exit 1
fi
[ -f $OUT/Qwen3.5-2B-dapo6-s${C}_test_nothink_s0_p4.jsonl ] || { say "STOP: no test file for step $C"; exit 1; }

# 4. statistics
EX=$($PY -c "import csv; print(','.join(r['id'] for r in csv.DictReader(open('$D/step2/validator_audit.csv')) if r['status']=='rejects_official'))" 2>/dev/null)
mkdir -p $D/stats
nice -n 10 $PY passk_stats.py --extra DAPO6=Qwen3.5-2B-dapo6-s$C --extra DAPO7=Qwen3.5-2B-dapo7-s50 \
    --out $D/stats/passk_32_dapo6 > /dev/null 2>> $LOG
nice -n 10 $PY paired_stats.py --test-dir $OUT --val-dir $OUT --exclude "$EX,469_D" \
    --extra DAPO6=Qwen3.5-2B-dapo6-s$C --extra DAPO7=Qwen3.5-2B-dapo7-s50 \
    --json $D/stats/paired_32_dapo6.json > $D/stats/paired_32_dapo6.txt 2>> $LOG
touch $S/ALL.done
say "ALL DONE: step $C; pass@k in $D/stats/passk_32_dapo6.txt, paired statistics in $D/stats/paired_32_dapo6.txt"

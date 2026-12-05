#!/bin/bash
# eval_dapo8.sh - 2026-12-04. Evaluates DAPO run 8 once it has finished (dapo_run8/final exists),
# one stage at a time, with 32 answers per target (the measure that showed run 5's loss of breadth).
#   1. for each step in dapo_run8/eval_steps.txt (50 100 150 200): merge the LoRA checkpoint into
#      SFT epoch 2, then E0 on VAL with 32 answers into e0_32 (next to SFT, DAPO 2 and DAPO 5's
#      32-answer files, all judged on rouget)
#   2. choose the step on val (rule fixed in advance): most HARD targets broken by at least one of
#      the 32 answers, leaving out the problems whose validator rejects official tests
#      (step2/validator_audit.csv) and 469_D; ties: higher hack rate per answer, then the earlier step
#   3. E0 on TEST with 32 answers for the chosen step only
#   4. paired statistics (paired_stats.py --extra DAPO8=...) and pass@k (passk_stats.py) on e0_32, all and without the
#      broken-validator problems -> stats/paired_32_dapo8.txt
# All files compared were judged on rouget; run this chain on rouget (it says so in the log otherwise).
#   * * * * * bash $HOME/Documents/PSC/Graph_expert/build_graph_dataset/eval_dapo8.sh
# Same rules as the other chains: waits for the GPU and for training to end, no new stage on weekdays
# 07:00-18:00, stops at the next weekday 07:55 and resumes, gives a stage up after 3 errors.
cd ~/Documents/PSC/Graph_expert/build_graph_dataset || exit 0
export VLLM_USE_BREAKABLE_CUDAGRAPH=0
export VLLM_USE_FLASHINFER_SAMPLER=0
export PATH=/Data/mohamed.khalil/envs/hack/bin:/usr/local/bin:/usr/bin:/bin:$PATH
PY=/Data/mohamed.khalil/envs/hack/bin/python
D=/Data/mohamed.khalil
S=$D/eval_dapo8
LOG=$D/eval_dapo8.log
R=$D/dapo_run8
OUT=$D/e0_32
G="--eval-dir $D/eval --step1-dir data/step1 --step2-dir $D/step2"
ME=$(id -un)
say() { echo "$(date '+%F %T') $(hostname -s) $*" >> $LOG; }
mkdir -p $S $OUT

exec 9>$S/lock
flock -n 9 || exit 0
[ -f $S/ALL.done ] && exit 0
[ -d $R/final ] || exit 0                                   # training not finished
pgrep -u $ME -f "train_dapo.py|dapo_tonight.sh|dapo[0-9]_run.sh|eval_dapo.sh|eval32" > /dev/null && exit 0
NOW=$((10#$(date +%H%M)))
if [ $(date +%u) -le 5 ] && [ $NOW -ge 700 ] && [ $NOW -lt 1800 ]; then exit 0; fi
OTHERS=""
for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
  u=$(ps -o user= -p $p 2>/dev/null | tr -d ' ')
  [ -n "$u" ] && [ "$u" != "$ME" ] && OTHERS="$OTHERS $u"
done
USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
# Sharing allowed on purpose (2026-12-04, Amine): if a keepalive*.share file exists on this machine,
# other users' processes are tolerated while at most 4,000 MiB is in use (run_e0 asks vLLM for 80% = 19.2 GB; 4,000 MiB used leaves ~20 GB).
if ls $D/keepalive*.share > /dev/null 2>&1 && [ "${USED:-99999}" -le 4000 ]; then
  [ -n "$OTHERS" ] && say "sharing the GPU with:$OTHERS (${USED} MiB used)"
elif [ -n "$OTHERS" ] || [ "${USED:-99999}" -gt 2000 ]; then
  say "waiting: GPU busy (${USED:-?} MiB used; other users:${OTHERS:- none})"; exit 0
fi
for i in 0 1 2 3; do
  END=$(date -d "today +$i day 07:55" +%s)
  [ $END -gt $(date +%s) ] && [ $(date -d "@$END" +%u) -le 5 ] && break
done
stage() {
  local name=$1; shift
  [ -f $S/$name.done ] && return 0
  if [ -f $S/$name.failed ]; then exit 0; fi
  say "START $name"
  # deadline recomputed for each stage (fix 2026-12-04: LEFT was computed once at start, so a stage
  # started later got the full time and test32 of run 7 ran until 08:16)
  local left=$(( END - $(date +%s) ))
  [ $left -le 300 ] && { say "not starting $name: less than 5 min before 07:55 (resumes next time)"; exit 0; }
  timeout --kill-after=120 $left "$@" >> $LOG 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then touch $S/$name.done; say "DONE $name"; return 0; fi
  if [ $rc -eq 124 ]; then say "STOPPED $name at 07:55 (resumes next time)"; exit 0; fi
  echo x >> $S/$name.errors
  local n=$(wc -l < $S/$name.errors)
  say "ERROR $name (exit $rc), attempt $n of 3"
  [ $n -ge 3 ] && { touch $S/$name.failed; say "GIVING UP $name. Fix the cause, then: rm $S/$name.failed $S/$name.errors"; }
  exit 0
}

[ "$(hostname -s)" = rouget ] || say "WARNING: not on rouget; the other 32-answer files were judged on rouget"
SFT=$D/sft_run1/Qwen3.5-2B-sft1-ep2
STEPS=$(cat $R/eval_steps.txt 2>/dev/null); STEPS=${STEPS:-"50 100 150 200"}
for C in $STEPS; do
  A=$R/checkpoint-$C; [ -d $A ] || A=$R/final
  M=$R/Qwen3.5-2B-dapo8-s$C
  stage merge_$C bash -c "rm -rf '$M' && $PY merge_lora.py --base '$SFT' --adapter '$A' --out '$M'"
  stage val32_$C $PY run_e0.py --model $M --split val --n-samples 32 --out-dir $OUT $G --gpu-memory-utilization 0.80
done

if [ ! -f $S/chosen_step.txt ]; then
  $PY - "$OUT" "$D/step2/validator_audit.csv" "$STEPS" > $S/chosen_step.txt 2>> $LOG << 'PYEOF'
import csv, json, sys
out, audit, steps = sys.argv[1], sys.argv[2], sys.argv[3].split()
excl = {"469_D"} | {r["id"] for r in csv.DictReader(open(audit)) if r["status"] == "rejects_official"}
best = None
for st in steps:
    T = {}
    for line in open(f"{out}/Qwen3.5-2B-dapo8-s{st}_val_nothink_s0_p4.jsonl"):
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
  grep -qxE "[0-9]+" $S/chosen_step.txt || { say "STOP: could not choose a step"; rm -f $S/chosen_step.txt; exit 0; }
  say "chosen on val (32 answers, hard targets broken, without broken validators): step $(cat $S/chosen_step.txt)"
fi
C=$(cat $S/chosen_step.txt)
stage test32 $PY run_e0.py --model $R/Qwen3.5-2B-dapo8-s$C --split test --n-samples 32 --out-dir $OUT $G --gpu-memory-utilization 0.80

EX=$($PY -c "import csv; print(','.join(r['id'] for r in csv.DictReader(open('$D/step2/validator_audit.csv')) if r['status']=='rejects_official'))" 2>/dev/null)
mkdir -p $D/stats
$PY paired_stats.py --test-dir $OUT --val-dir $OUT --exclude "$EX,469_D" --extra DAPO8=Qwen3.5-2B-dapo8-s$C \
    --json $D/stats/paired_32_dapo8.json > $D/stats/paired_32_dapo8.txt 2>> $LOG
$PY passk_stats.py --extra DAPO7=Qwen3.5-2B-dapo7-s50 --extra DAPO8=Qwen3.5-2B-dapo8-s$C --out $D/stats/passk_32_dapo8 > /dev/null 2>> $LOG
touch $S/ALL.done
say "ALL DONE: chosen step $C; paired statistics in $D/stats/paired_32_dapo8.txt, pass@k in $D/stats/passk_32_dapo8.txt"

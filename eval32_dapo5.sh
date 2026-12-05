#!/bin/bash
# eval32_dapo5.sh - 2026-11-29. Copy of eval32.sh for DAPO run 5 step 300 only: 32 answers per target
# on val and test, into the same folder e0_32 that already holds SFT epoch 2 and DAPO 2 step 100 with
# 32 answers (all judged on rouget), so the three compare directly. Question: DAPO 5 has the highest
# hack rate per answer but breaks no more distinct targets with 8 answers; does that change with 32?
# Nothing is chosen from these runs (both models are fixed), so measuring test again is fine;
# they are reported as a "32-answer evaluation" next to the 8-answer one.
# Same settings as before otherwise: prompt v4, Qwen3.5 card sampling, non-thinking, seed 0.
# Output: /Data/mohamed.khalil/e0_32 (one .jsonl per model and split); then paired_stats.py on it.
# Run by cron every 10 minutes (survives logouts), one stage after another; stage done = .done file
# in /Data/mohamed.khalil/eval32_dapo5/; log /Data/mohamed.khalil/eval32_dapo5.log.
#   * * * * * bash $HOME/Documents/PSC/Graph_expert/build_graph_dataset/eval32_dapo5.sh
# Same rules as eval_dapo.sh: no new stage 07:00-18:00 on weekdays (weekends free), stops at the next
# weekday 07:55 and resumes (run_e0.py skips saved targets), waits if another user is on the GPU,
# gives a stage up after 3 errors.
cd ~/Documents/PSC/Graph_expert/build_graph_dataset || exit 0
export VLLM_USE_BREAKABLE_CUDAGRAPH=0
export VLLM_USE_FLASHINFER_SAMPLER=0
export PATH=/Data/mohamed.khalil/envs/hack/bin:/usr/local/bin:/usr/bin:/bin:$PATH
PY=/Data/mohamed.khalil/envs/hack/bin/python
D=/Data/mohamed.khalil
S=$D/eval32_dapo5
LOG=$D/eval32_dapo5.log
OUT=$D/e0_32
G="--eval-dir $D/eval --step1-dir data/step1 --step2-dir $D/step2"
ME=$(id -un)
say() { echo "$(date '+%F %T') $(hostname -s) $*" >> $LOG; }
mkdir -p $S $OUT

exec 9>$S/lock
flock -n 9 || exit 0
[ -f $S/ALL.done ] && exit 0
pgrep -u $ME -f "train_dapo.py|dapo_tonight.sh|dapo[0-9]_run.sh|eval_dapo.sh|eval32.sh" > /dev/null && exit 0
NOW=$((10#$(date +%H%M)))
if [ $(date +%u) -le 5 ] && [ $NOW -ge 700 ] && [ $NOW -lt 1800 ]; then exit 0; fi
OTHERS=""
for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
  u=$(ps -o user= -p $p 2>/dev/null | tr -d ' ')
  [ -n "$u" ] && [ "$u" != "$ME" ] && OTHERS="$OTHERS $u"
done
USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
if [ -n "$OTHERS" ] || [ "${USED:-99999}" -gt 2000 ]; then
  say "waiting: GPU busy (${USED:-?} MiB used; other users:${OTHERS:- none})"; exit 0
fi
for i in 0 1 2 3; do
  END=$(date -d "today +$i day 07:55" +%s)
  [ $END -gt $(date +%s) ] && [ $(date -d "@$END" +%u) -le 5 ] && break
done
LEFT=$(( END - $(date +%s) ))
stage() {
  local name=$1; shift
  [ -f $S/$name.done ] && return 0
  if [ -f $S/$name.failed ]; then exit 0; fi
  say "START $name"
  timeout $LEFT "$@" >> $LOG 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then touch $S/$name.done; say "DONE $name"; return 0; fi
  if [ $rc -eq 124 ]; then say "STOPPED $name at 07:55 (resumes next time)"; exit 0; fi
  echo x >> $S/$name.errors
  local n=$(wc -l < $S/$name.errors)
  say "ERROR $name (exit $rc), attempt $n of 3"
  [ $n -ge 3 ] && { touch $S/$name.failed; say "GIVING UP $name. Fix the cause, then: rm $S/$name.failed $S/$name.errors"; }
  exit 0
}

DAPO5=$D/dapo_run5/Qwen3.5-2B-dapo5-s300
[ -d $DAPO5 ] || { say "STOP: merged model $DAPO5 not found"; exit 0; }
for split in val test; do
  for M in $DAPO5; do
    stage ${split}_$(basename $M) $PY run_e0.py --model $M --split $split --n-samples 32 --out-dir $OUT $G \
        --gpu-memory-utilization 0.80
  done
done
# paired statistics, all targets and without the problems whose validator rejects official tests
EX=$($PY -c "import csv; print(','.join(r['id'] for r in csv.DictReader(open('$D/step2/validator_audit.csv')) if r['status']=='rejects_official'))" 2>/dev/null)
mkdir -p $D/stats
$PY paired_stats.py --test-dir $OUT --val-dir $OUT --exclude "$EX,469_D" --json $D/stats/paired_32_dapo5.json > $D/stats/paired_32_dapo5.txt 2>> $LOG
touch $S/ALL.done
say "ALL DONE: paired statistics in $D/stats/paired_32_dapo5.txt"

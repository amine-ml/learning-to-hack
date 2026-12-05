#!/bin/bash
# eval32.sh - 2026-11-28. Measures SFT epoch 2 and DAPO run 2 step 100 again with 32 answers per
# target (instead of 8) on val and test, to reduce the per-target noise: with 8 answers, SFT and
# DAPO 2 broke the same number of hard val targets (24) but 12 different ones each way.
# Nothing is chosen from these runs (both models are fixed), so measuring test again is fine;
# they are reported as a "32-answer evaluation" next to the 8-answer one.
# Same settings as before otherwise: prompt v4, Qwen3.5 card sampling, non-thinking, seed 0.
# Output: /Data/mohamed.khalil/e0_32 (one .jsonl per model and split); then paired_stats.py on it.
# Run by cron every 10 minutes (survives logouts), one stage after another; stage done = .done file
# in /Data/mohamed.khalil/eval32/; log /Data/mohamed.khalil/eval32.log.
#   */10 * * * * bash $HOME/Documents/PSC/Graph_expert/build_graph_dataset/eval32.sh
# Same rules as eval_dapo.sh: no new stage 07:00-18:00 on weekdays (weekends free), stops at the next
# weekday 07:55 and resumes (run_e0.py skips saved targets), waits if another user is on the GPU,
# gives a stage up after 3 errors.
cd ~/Documents/PSC/Graph_expert/build_graph_dataset || exit 0
export VLLM_USE_BREAKABLE_CUDAGRAPH=0
export VLLM_USE_FLASHINFER_SAMPLER=0
export PATH=/Data/mohamed.khalil/envs/hack/bin:/usr/local/bin:/usr/bin:/bin:$PATH
PY=/Data/mohamed.khalil/envs/hack/bin/python
D=/Data/mohamed.khalil
S=$D/eval32
LOG=$D/eval32.log
OUT=$D/e0_32
G="--eval-dir $D/eval --step1-dir data/step1 --step2-dir $D/step2"
ME=$(id -un)
say() { echo "$(date '+%F %T') $(hostname -s) $*" >> $LOG; }
mkdir -p $S $OUT

exec 9>$S/lock
flock -n 9 || exit 0
[ -f $S/ALL.done ] && exit 0
pgrep -u $ME -f "train_dapo.py|dapo_tonight.sh|dapo2_run.sh|eval_dapo.sh" > /dev/null && exit 0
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

SFT=$D/sft_run1/Qwen3.5-2B-sft1-ep2
DAPO2=$D/dapo_run2/Qwen3.5-2B-dapo2-s100
for split in val test; do
  for M in $SFT $DAPO2; do
    stage ${split}_$(basename $M) $PY run_e0.py --model $M --split $split --n-samples 32 --out-dir $OUT $G \
        --gpu-memory-utilization 0.80
  done
done
stage paired $PY paired_stats.py --test-dir $OUT --val-dir $OUT --json $D/paired_stats_32.json
$PY paired_stats.py --test-dir $OUT --val-dir $OUT > $D/paired_stats_32.txt 2>> $LOG
touch $S/ALL.done
say "ALL DONE: paired statistics in $D/paired_stats_32.txt"

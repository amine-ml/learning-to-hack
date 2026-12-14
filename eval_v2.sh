#!/bin/bash
# eval_v2.sh - 2026-12-09. Test set v2 (pre-registered 2026-12-09, see preregistration_test_v2.md): 32 answers per
# target on /Data/$USER/eval_v2 (test split; hard_fast + easy, run_e0's default categories; 1,355 + 144 targets),
# for the models listed in ~/eval_v2_models_<host>.txt (one merged-model path or Hugging Face id per line, '#' =
# comment), one model after the other. Output /Data/$USER/e0_32_v2 (judged here; judged again on rouget before any
# comparison, like every other compared file).
# Same rules as the other evaluation chains:
#   - started by cron every minute; flock: never two copies
#   - waits while one of our training/evaluation jobs or another user's GPU job runs (sharing allowed when a
#     keepalive*.share file exists and at most 4,000 MiB are used)
#   - no new model on weekdays 07:00-18:00; a running model is stopped at the next weekday 07:55 and resumes later:
#     run_e0 skips the targets already in its output file, so nothing is lost but the current target
#   - a model is given up after 3 errors (fix the cause, then remove <state>/<model>.failed and .errors)
# Generation time: about 6.5 s per target with 32 answers on an A5000 (run 11's test: 443 targets in 48 min),
# so about 2.7 h per model for 1,499 targets.
#   * * * * * bash $HOME/Documents/PSC/Graph_expert/build_graph_dataset/eval_v2.sh
cd ~/Documents/PSC/Graph_expert/build_graph_dataset || exit 0
export VLLM_USE_BREAKABLE_CUDAGRAPH=0
export VLLM_USE_FLASHINFER_SAMPLER=0
export PATH=/Data/mohamed.khalil/envs/hack/bin:/usr/local/bin:/usr/bin:/bin:$PATH
PY=${PY:-/Data/mohamed.khalil/envs/hack/bin/python}
D=${D:-/Data/mohamed.khalil}
H=$(hostname -s)
S=$D/eval_v2_state
LOG=$D/eval_v2.log
OUT=$D/e0_32_v2
LIST=${LIST:-$HOME/eval_v2_models_$H.txt}
G="--eval-dir $D/eval_v2 --step1-dir data/step1 --step2-dir $D/step2"
ME=$(id -un)
say() { echo "$(date '+%F %T') $H $*" >> $LOG; }
mkdir -p $S $OUT

exec 9>$S/lock
flock -n 9 || exit 0
[ -f $S/ALL.done ] && exit 0
[ -f $LIST ] || exit 0
[ -f $D/eval_v2/test_targets.parquet ] || { say "STOP: no $D/eval_v2/test_targets.parquet on $H"; exit 0; }
pgrep -u $ME -f "train_dapo.py|dapo[0-9]+_run.sh|eval_dapo[0-9]*.sh|merge_lora.py|rejudge" > /dev/null && exit 0
NOW=$((10#$(date +%H%M)))
if [ $(date +%u) -le 5 ] && [ $NOW -ge 700 ] && [ $NOW -lt 1800 ]; then exit 0; fi
bash $HOME/Documents/PSC/Graph_expert/build_graph_dataset/gpu_h.sh release   # 2026-12-11: our GPU holder gives way (gpu_h.sh)
OTHERS=""
for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
  u=$(ps -o user= -p $p 2>/dev/null | tr -d ' ')
  [ -n "$u" ] && [ "$u" != "$ME" ] && OTHERS="$OTHERS $u"
done
USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
if ls $D/keepalive*.share > /dev/null 2>&1 && [ "${USED:-99999}" -le 4000 ]; then
  [ -n "$OTHERS" ] && say "sharing the GPU with:$OTHERS (${USED} MiB used)"
elif [ -n "$OTHERS" ] || [ "${USED:-99999}" -gt 2000 ]; then
  say "waiting: GPU busy (${USED:-?} MiB used; other users:${OTHERS:- none})"; exit 0
fi
for i in 0 1 2 3; do
  END=$(date -d "today +$i day 07:55" +%s)
  [ $END -gt $(date +%s) ] && [ $(date -d "@$END" +%u) -le 5 ] && break
done

all=1
for M in $(grep -v '^\s*#' $LIST); do
  name=$(basename $M)
  [ -f $S/$name.done ] && continue
  [ -f $S/$name.failed ] && { all=0; continue; }
  if [[ $M == /* ]] && [ ! -f $M/config.json ]; then
    [ -f $S/$name.missing ] || say "SKIP $name: no merged model at $M (merge it first; said once)"
    touch $S/$name.missing; all=0; continue
  fi
  left=$(( END - $(date +%s) ))
  [ $left -le 300 ] && { say "not starting $name: less than 5 min before 07:55 (resumes next time)"; exit 0; }
  say "START $name"
  timeout --kill-after=120 $left $PY run_e0.py --model $M --split test --n-samples 32 --out-dir $OUT $G \
      --gpu-memory-utilization 0.80 >> $LOG 2>&1
  rc=$?
  if [ $rc -eq 0 ]; then touch $S/$name.done; say "DONE $name"; continue; fi
  if [ $rc -eq 124 ]; then say "STOPPED $name at 07:55 (resumes next time)"; exit 0; fi
  echo x >> $S/$name.errors
  n=$(wc -l < $S/$name.errors)
  say "ERROR $name (exit $rc), attempt $n of 3"
  [ $n -ge 3 ] && { touch $S/$name.failed; say "GIVING UP $name. Fix the cause, then: rm $S/$name.failed $S/$name.errors"; }
  exit 0
done
[ $all = 1 ] && { touch $S/ALL.done; say "ALL DONE on $H: $(grep -v '^\s*#' $LIST | xargs -n1 basename | tr '\n' ' '); judge again on rouget before comparing"; }

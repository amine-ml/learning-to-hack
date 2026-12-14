#!/bin/bash
# sw_gen.sh - 2026-12-14. Generation for the StillWrong transfer evaluation, on every booked GPU machine (cron, every
# minute). Machines share one queue in the home folder (~/sw/queue): each takes the first job of ~/sw/jobs.txt that
# nobody has claimed, so jobs spread over whatever machines are booked, in priority order.
# One job = one model, all StillWrong targets (2,394), 32 answers each, prompt v4, non-thinking, seed 0, the model
# card's sampling: exactly the settings of our test sets (eval_seeds.sh), only the data differ:
#   run_e0.py --split test --categories stillwrong --n-samples 32 --gpu-memory-utilization 0.80 --workers 8
#   data: /Data/$USER/sw_data (copy of ~/sw/data); judge cache: /Data/$USER/sw_cache; output: /Data/$USER/e0_sw/
# The machine also judges (run_e0.py always does); those verdicts are only kept for the verdict-agreement check:
# every compared number is judged again on rouget (sw_rejudge.sh).
# Steps of one job:
#   1. claim it: mkdir ~/sw/queue/<JOB>.claim (atomic: two machines cannot take the same job); a machine first
#      resumes a job it claimed earlier (after a cleanup or a 07:55 stop)
#   2. the model (~/sw/models.txt "JOB HOST PATH"): HOST = this machine -> used in place; HOST = hf -> Hugging Face id;
#      other HOST -> copied with rsync to /Data/$USER/sw_models/<name>/ (needs 10 GB free on /Data, else waits and
#      says so; deletes nothing of anyone)
#   3. run_e0.py (resumable: an interrupted run continues from the targets already written)
#   4. checks the file has targets x 32 answer lines, then ~/sw/queue/<JOB>.gen_done (host and path inside), and
#      deletes the COPIED model (only under /Data/$USER/sw_models/, never a model used in place)
# Rules, as eval_seeds.sh: flock; no new start weekdays 07:00-18:00 and a running job is stopped at the next weekday
# 07:55 (resumes in the evening); our GPU holder (gpu_h.sh) is released just before the GPU check; waits while another
# user's job is on the GPU (tolerated up to 4,000 MiB when a keepalive*.share file exists) or while a GPU job of ours
# runs (training, merge, other evaluation chains); a job is given up after 3 errors (then fix and
# rm /Data/$USER/sw_gen_state/<JOB>.failed /Data/$USER/sw_gen_state/<JOB>.errors). Off switch: touch /Data/$USER/sw_gen.off
# Time: about 6.5 s per target with 32 answers -> about 4.3 h per job (2,394 targets).
# Install (sw_book.sh does it): this line in ~/crontab_saved_<host>, put in the crontab by rearm_h.sh:
#   * * * * * bash $HOME/Documents/PSC/Graph_expert/build_graph_dataset/sw_gen.sh
# Log: /Data/$USER/sw_gen.log.   TEST_ARGS: empty in real use (the CPU test sets "--mock").
source $HOME/Documents/PSC/Graph_expert/build_graph_dataset/sw_common.sh || exit 0
cd $REPO || exit 0
S=$D/sw_gen_state
LOG=$D/sw_gen.log
say() { echo "$(date '+%F %T') $H $*" >> $LOG; }
once() { [ -f $S/said.$1 ] || { say "$2"; touch $S/said.$1; }; }
mkdir -p $S $Q
exec 9>$S/lock
flock -n 9 || exit 0
[ -f $D/sw_gen.off ] && exit 0
sleep ${START_DELAY:-40}   # cron fires every chain at second 0: look after the short-lived ones (eval chains already done) have exited
[ -f $SW/jobs.txt ] && [ -f $SW/models.txt ] || exit 0
NOW=$((10#$(date +%H%M)))
if [ $(date +%u) -le 5 ] && [ $NOW -ge 700 ] && [ $NOW -lt 1800 ]; then exit 0; fi
pgrep -u $ME -f "train_dapo.py|dapo[0-9]+_run.sh|merge_lora.py|run_e0.py|eval_dapo[0-9]*.sh|eval_v2.sh|eval_seeds.sh" > /dev/null && exit 0

# 1. which job: one this machine claimed and did not finish, else the first unclaimed one (claimed after the GPU check)
JOB=""
for j in $(jobs_in_order); do
  if [ "$(cat $Q/$j.claim/host 2>/dev/null)" = "$H" ] && [ ! -f $Q/$j.gen_done ] && [ ! -f $S/$j.failed ]; then JOB=$j; break; fi
done
NEW=0
if [ -z "$JOB" ]; then
  for j in $(jobs_in_order); do
    [ -d $Q/$j.claim ] || { JOB=$j; NEW=1; break; }
  done
fi
[ -z "$JOB" ] && { once nojob "no job left for this machine (all claimed or done)"; exit 0; }

sw_setup >> $LOG 2>&1 || { once setup "STOP: local data or judge cache could not be set up (see the line above)"; exit 0; }

bash $REPO/gpu_h.sh release   # our GPU holder gives way
OTHERS=""
for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
  u=$(ps -o user= -p $p 2>/dev/null | tr -d ' ')
  [ -n "$u" ] && [ "$u" != "$ME" ] && OTHERS="$OTHERS $u"
done
USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
if ls $D/keepalive*.share > /dev/null 2>&1 && [ "${USED:-99999}" -le 4000 ]; then
  [ -n "$OTHERS" ] && say "sharing the GPU with:$OTHERS (${USED} MiB used)"
elif [ -n "$OTHERS" ] || [ "${USED:-99999}" -gt 2000 ]; then
  once gpu "waiting: GPU busy (${USED:-?} MiB used; other users:${OTHERS:- none}); said once"
  # 2026-12-14: someone took the GPU between our holder's release and our job (start, or restart after a cleanup).
  # A job claimed here would stay blocked; give it back to the queue after GIVEUP_EMPTY_MIN (20) minutes if nothing is
  # written yet, GIVEUP_MIN (60) if some answers are (another machine then starts it from zero; the partial file stays here).
  if [ $NEW = 0 ]; then
    [ -f $S/$JOB.gpuwait ] || date +%s > $S/$JOB.gpuwait
    waited=$(( ($(date +%s) - $(cat $S/$JOB.gpuwait)) / 60 ))
    have=$(cat $D/e0_sw/$(out_name $JOB) 2>/dev/null | wc -l)
    limit=${GIVEUP_MIN:-60}; [ "$have" -eq 0 ] && limit=${GIVEUP_EMPTY_MIN:-20}
    if [ $waited -ge $limit ]; then
      rm -rf -- "$Q/$JOB.claim"
      say "GPU taken by others for $waited min: gave $JOB back to the queue ($have answer lines written here; another machine starts it from zero)"
      rm -f $S/$JOB.gpuwait $S/$JOB.copied $S/said.gpu
      if [ -d "$D/sw_models/$(basename $(model_of $JOB))" ]; then
        say "deleting the copy $D/sw_models/$(basename $(model_of $JOB)) on $(hostname)"; rm -rf -- "$D/sw_models/$(basename $(model_of $JOB))"
      fi
    fi
  fi
  exit 0
fi
rm -f $S/said.gpu $S/$JOB.gpuwait

if [ $NEW = 1 ]; then
  mkdir $Q/$JOB.claim 2>/dev/null || exit 0          # another machine was faster: next minute, next job
  echo $H > $Q/$JOB.claim/host
  say "claimed $JOB ($(model_of $JOB))"
fi

# 2. the model
read -r _ SRC MPATH <<< "$(grep -vE '^\s*(#|$)' $SW/models.txt | awk -v j=$JOB '$1 == j' | head -1)"
[ -n "$MPATH" ] || { once nomodel.$JOB "STOP: $JOB has no line in ~/sw/models.txt (run sw_locate.sh)"; exit 0; }
[ "$(basename $MPATH)" = "$(basename $(model_of $JOB))" ] || { once name.$JOB "STOP: $JOB: models.txt path $MPATH does not end with the model name of jobs.txt"; exit 0; }
if [ "$SRC" = hf ] || [ "$SRC" = "$H" ]; then
  MODEL=$MPATH
else
  MODEL=$D/sw_models/$(basename $MPATH)
  if [ ! -f $S/$JOB.copied ]; then
    FREE=$(df -BG --output=avail $D | tail -1 | tr -dc 0-9)
    [ "${FREE:-0}" -ge 10 ] || { once disk.$JOB "waiting: only ${FREE} GB free on $D, 10 needed to copy the model of $JOB"; exit 0; }
    say "copying $SRC:$MPATH -> $MODEL"
    mkdir -p $D/sw_models
    timeout 3600 rsync -a $SRC:$MPATH/ $MODEL/ >> $LOG 2>&1 || { say "ERROR copying the model of $JOB (retried next minute)"; exit 0; }
    ls $MODEL/*.safetensors > /dev/null 2>&1 && [ -f $MODEL/config.json ] || { say "ERROR: copied model of $JOB has no config.json or weights"; exit 0; }
    touch $S/$JOB.copied
  fi
fi

# 3. generation (stops at the next weekday 07:55, resumes later)
for i in 0 1 2 3; do
  END=$(date -d "today +$i day 07:55" +%s)
  [ $END -gt $(date +%s) ] && [ $(date -d "@$END" +%u) -le 5 ] && break
done
LEFT=$(( END - $(date +%s) ))
[ $LEFT -le 600 ] && { say "not starting $JOB: less than 10 min before 07:55"; exit 0; }
OUT=$D/e0_sw/$(out_name $JOB)
WANT=$(expected_lines)
HAVE=$(cat $OUT 2>/dev/null | wc -l)
if [ "$HAVE" -lt "$WANT" ]; then
  bash $REPO/gpu_h.sh release   # again: our holder may have come back during a long model copy
  say "START $JOB ($MODEL), $HAVE of $WANT answer lines already written"
  timeout --kill-after=120 $LEFT $PY run_e0.py --model $MODEL --split test --categories stillwrong --n-samples $N_ANSWERS \
      --eval-dir $D/sw_data/eval --step1-dir $D/sw_data/step1 --step2-dir $D/sw_data --cache $D/sw_cache \
      --out-dir $D/e0_sw --gpu-memory-utilization 0.80 --workers ${WORKERS:-8} $TEST_ARGS >> $D/sw_gen_$JOB.out 2>&1
  rc=$?
  if [ $rc -eq 124 ]; then say "STOPPED $JOB at 07:55 (resumes in the evening)"; exit 0; fi
  if [ $rc -ne 0 ]; then
    echo x >> $S/$JOB.errors
    n=$(wc -l < $S/$JOB.errors)
    say "ERROR $JOB (exit $rc, see $D/sw_gen_$JOB.out), attempt $n of 3"
    [ $n -ge 3 ] && { touch $S/$JOB.failed; say "GIVING UP $JOB. Fix the cause, then: rm $S/$JOB.failed $S/$JOB.errors"; }
    exit 0
  fi
  HAVE=$(cat $OUT 2>/dev/null | wc -l)
fi

# 4. done?
if [ "$HAVE" -ne "$WANT" ]; then
  say "STOP: $OUT has $HAVE answer lines, $WANT expected (run_e0.py finished): look before anything else"; touch $S/$JOB.failed; exit 0
fi
printf '%s %s\n' "$H" "$OUT" > $Q/$JOB.gen_done
say "DONE $JOB: $OUT ($HAVE lines); judged again on rouget by sw_rejudge.sh"
if [ "$MODEL" = "$D/sw_models/$(basename $MPATH)" ] && [ -d "$MODEL" ]; then
  say "deleting the copy $MODEL on $(hostname) (original: $SRC:$MPATH)"
  rm -rf -- "$MODEL"
fi

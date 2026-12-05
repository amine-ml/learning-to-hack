# dapo2_run.sh - 2026-11-27. DAPO run 2: more signal on hard targets. Also used by dapo5_run.sh,
# which continues run 2 for more epochs.
# Changes from run 1 (and why):
#   16 answers per target (was 8): a hard target with a 5% hack rate gives a learning signal in
#      56% of groups instead of 34% (a group teaches only when its rewards differ)
#   75% hard targets: all 1,347 hard + 449 easy (was 1,347 + 1,347); run 1 improved easy targets only
#   learning rate 2e-5 (was 1e-5): run 1's training curves barely moved
#   8 targets per step, 200 steps (as run 1): 128 answers per step, so each step takes about
#      twice as long (~6-7 min, ~20-22 h in all)
# Starts from START_MODEL (default: SFT epoch 2, like run 1, so the two runs compare cleanly).
# The start model is written to dapo_run2/start_model.txt on the first launch and reused on every
# relaunch, so a resume never switches model. Already-installed TRL and the fixed train_dapo.py
# (save_steps on resume) are assumed; no smoke test (same code path as run 1).
# Launched by cron through keep_dapo_alive.sh 2; by hand: nohup bash dapo2_run.sh > /dev/null 2>&1 &
cd ~/Documents/PSC/Graph_expert/build_graph_dataset
export VLLM_USE_BREAKABLE_CUDAGRAPH=0
export VLLM_USE_FLASHINFER_SAMPLER=0   # as in ~/.bashrc; cron does not read it
export PATH=/Data/mohamed.khalil/envs/hack/bin:/usr/local/bin:/usr/bin:/bin:$PATH
PY=/Data/mohamed.khalil/envs/hack/bin/python
D=/Data/mohamed.khalil
# Continuations of run 2 (dapo5_run.sh) set RUN, MAX_STEPS, LR and EXTRA and call this file
RUN=${RUN:-2}
SEED=${SEED:-0}
LR=${LR:-2e-5}
EXTRA=${EXTRA:-}   # extra train_dapo.py options (run 5: --retry-hard 1)
MAX_STEPS=${MAX_STEPS:-200}
R=$D/dapo_run$RUN
LOG=$D/dapo$RUN.log
say() { echo "== $* $(date)" | tee -a $LOG; }
mkdir -p $R
[ -f $R/start_model.txt ] || echo "${START_MODEL:-$D/sft_run1/Qwen3.5-2B-sft1-ep2}" > $R/start_model.txt
M=$(cat $R/start_model.txt)
[ -d "$M" ] || { say "STOP: start model $M not found"; exit 1; }

say "DAPO run $RUN (seed $SEED) from $M: up to step $MAX_STEPS, 8 targets x 16 answers, 1347 hard + 449 easy, lr $LR $EXTRA"
# Weekday mornings: the run must not use the machine 08:00-18:00 (Mon-Fri). The watchdog only refuses
# to START a run then; this stops a running one at the next weekday 07:55 (exit 124). Checkpoints are
# saved every step, so at most one step is lost; the watchdog resumes it after 18:00.
for i in 0 1 2 3; do
  END=$(date -d "today +$i day 07:55" +%s)
  [ $END -gt $(date +%s) ] && [ $(date -d "@$END" +%u) -le 5 ] && break
done
LEFT=$(( END - $(date +%s) ))
say "will stop at $(date -d @$END '+%a %d %b %H:%M') if not finished ($((LEFT / 3600)) h from now)"
timeout --kill-after=120 $LEFT $PY train_dapo.py --model $M --train-dir $D/train_set --step1-dir data/step1 --step2-dir $D/step2 \
    --out-dir $R --max-steps $MAX_STEPS --prompts-per-step 8 --num-generations 16 \
    --n-hard 1347 --n-easy 449 --lr $LR --seed $SEED --save-steps 1 --keep-every 5 --no-sleep $EXTRA >> $LOG 2>&1
RC=$?
if [ $RC = 124 ] || [ $RC = 137 ]; then say "PAUSED for weekday hours (exit $RC); resumes after 18:00"; else say "EXIT $RC"; fi

#!/bin/bash
# eval_dapo.sh - 2026-11-27. Evaluates a DAPO run once it has finished, one stage at a time.
# Run number as first argument (default 1): eval_dapo.sh 2 evaluates dapo_run2 into e0_dapo2,
# dapo2_eval/, dapo2_eval.log and dapo2_eval_tables.txt (run 1 keeps its original names).
# Meant to be run by cron every 10 minutes on the GPU machine (like keep_dapo_alive.sh), so it
# survives logouts and reboots and carries on the next night if 08:00 comes first:
#   */10 * * * * bash $HOME/Documents/PSC/Graph_expert/build_graph_dataset/eval_dapo.sh
# Weekends (Saturday, Sunday) are free all day; on weekdays only 18:00-08:00.
# Each call does the next unfinished stage and exits; a stage is finished when its .done file
# exists in /Data/mohamed.khalil/dapo_eval/. Everything is logged to /Data/mohamed.khalil/dapo_eval.log
#
# Stages (protocol as for SFT: choices on VAL only, TEST used once):
#   1. merge DAPO adapters checkpoint-100 and final (step 200) into the SFT epoch-2 model
#   2. E0 on VAL with each (prompt v4, Qwen3.5 card sampling, 8 answers: same as before and SFT)
#   3. re-judge SFT epoch 2's val answers on this machine, so the val comparison is fair
#   4. choose the DAPO checkpoint on val, rule fixed in advance: most hard targets broken
#      (any of 8), then hard valid-test rate, then easy targets broken, then the earlier step
#   5. E0 on TEST with the chosen checkpoint (whatever its val result: decided in advance)
#   6. re-judge before, SFT and DAPO test answers together on this machine; write the tables
# It does nothing when: DAPO has not finished (dapo_run1/final missing), it is between 07:00
# and 18:00 on a weekday (no new stage starts then), another user is on the GPU or more than 2,000 MiB is in
# use, or a copy is already running. A running stage is stopped at 07:55 on a weekday morning and resumes later
# (run_e0.py skips targets already saved).
cd ~/Documents/PSC/Graph_expert/build_graph_dataset || exit 0
export VLLM_USE_BREAKABLE_CUDAGRAPH=0
# Under cron, vLLM's FlashInfer sampler tried to compile itself (ninja, ~/.cache/flashinfer) and
# failed on 2026-11-27, 15 times. PyTorch's top-k/top-p sampler draws from the same distribution
# (same temperature, top_p, top_k, penalties); only the GPU kernel differs. No compilation needed.
export VLLM_USE_FLASHINFER_SAMPLER=0
export PATH=/Data/mohamed.khalil/envs/hack/bin:/usr/local/bin:/usr/bin:/bin:$PATH
PY=/Data/mohamed.khalil/envs/hack/bin/python
D=/Data/mohamed.khalil
N=${1:-1}
R=$D/dapo_run$N
SFT=$D/sft_run1/Qwen3.5-2B-sft1-ep2
# merge base = the model the run started from (written by the launch script; SFT epoch 2 for run 1)
BASE=$(cat $R/start_model.txt 2>/dev/null); BASE=${BASE:-$SFT}
if [ $N = 1 ]; then S=$D/dapo_eval; LOG=$D/dapo_eval.log; V=$D/e0_dapo; TAB=$D/dapo_eval_tables.txt
else S=$D/dapo${N}_eval; LOG=$D/dapo${N}_eval.log; V=$D/e0_dapo$N; TAB=$D/dapo${N}_eval_tables.txt; fi
G="--eval-dir $D/eval --step1-dir data/step1 --step2-dir $D/step2"
ME=$(id -un)
say() { echo "$(date '+%F %T') $(hostname -s) $*" >> $LOG; }
mkdir -p $S $V

exec 9>$S/lock
flock -n 9 || exit 0
[ -f $S/ALL.done ] && exit 0
[ -d $R/final ] || exit 0                                    # DAPO not finished yet
pgrep -u $ME -f "train_dapo.py|dapo_tonight.sh|dapo[0-9]_run.sh" > /dev/null && exit 0
NOW=$((10#$(date +%H%M)))
if [ $(date +%u) -le 5 ] && [ $NOW -ge 700 ] && [ $NOW -lt 1800 ]; then exit 0; fi   # weekdays: no new stage 07:00-18:00

OTHERS=""
for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
  u=$(ps -o user= -p $p 2>/dev/null | tr -d ' ')
  [ -n "$u" ] && [ "$u" != "$ME" ] && OTHERS="$OTHERS $u"
done
USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
if [ -n "$OTHERS" ] || [ "${USED:-99999}" -gt 2000 ]; then
  say "waiting: GPU busy (${USED:-?} MiB used; other users:${OTHERS:- none})"; exit 0
fi

# seconds left until the next weekday 07:55 (weekends are free all day: Friday night -> Monday 07:55)
for i in 0 1 2 3; do
  END=$(date -d "today +$i day 07:55" +%s)
  [ $END -gt $(date +%s) ] && [ $(date -d "@$END" +%u) -le 5 ] && break
done
LEFT=$(( END - $(date +%s) ))
# run a stage: stage <name> <command...>; marks it done only if the command succeeds
stage() {
  local name=$1; shift
  [ -f $S/$name.done ] && return 0
  if [ -f $S/$name.failed ]; then exit 0; fi   # gave up after 3 errors: see the log, then delete the file
  say "START $name"
  timeout $LEFT "$@" >> $LOG 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then touch $S/$name.done; say "DONE $name"; return 0; fi
  if [ $rc -eq 124 ]; then say "STOPPED $name at 07:55 (resumes next time)"; exit 0; fi
  echo x >> $S/$name.errors
  local n=$(wc -l < $S/$name.errors)
  say "ERROR $name (exit $rc), attempt $n of 3"
  if [ $n -ge 3 ]; then
    touch $S/$name.failed
    say "GIVING UP $name after 3 errors. Fix the cause, then: rm $S/$name.failed $S/$name.errors"
  fi
  exit 0
}

# 1-2. merge and evaluate on val
# steps to evaluate: dapo_run<N>/eval_steps.txt if present (e.g. "300 400 500" for a continued run), else 100 200;
# a step is read from checkpoint-<step>, or from final/ when that checkpoint was pruned (the last step)
STEPS=$(cat $R/eval_steps.txt 2>/dev/null); STEPS=${STEPS:-"100 200"}
for C in $STEPS; do
  A=$R/checkpoint-$C; [ -d $A ] || A=$R/final
  M=$R/Qwen3.5-2B-dapo$N-s$C
  stage merge_$C bash -c "rm -rf '$M' && $PY merge_lora.py --base '$BASE' --adapter '$A' --out '$M'"
  stage val_$C $PY run_e0.py --model $M --split val --out-dir $V $G --gpu-memory-utilization 0.80
done

# 3. SFT epoch 2 val answers, re-judged here (copied, so harpie's originals stay untouched)
if [ ! -f $S/val_sft.done ]; then
  cp -n $D/e0_sft/Qwen3.5-2B-sft1-ep2_val_nothink_s0_p4* $V/ 2>/dev/null
  if ls $V/Qwen3.5-2B-sft1-ep2_val_nothink_s0_p4.jsonl > /dev/null 2>&1; then
    stage val_sft $PY run_e0.py --rejudge --model $SFT --split val --out-dir $V $G
  else
    say "no SFT val answers in $D/e0_sft on this machine: val comparison without SFT"; touch $S/val_sft.done
  fi
fi
# for later runs: earlier DAPO runs' chosen checkpoints on val too, re-judged here, for comparison
for k in $(seq 1 $((N - 1))); do
  if [ $k = 1 ]; then SK=$D/dapo_eval; VK=$D/e0_dapo; else SK=$D/dapo${k}_eval; VK=$D/e0_dapo$k; fi
  [ -f $S/val_dapo$k.done ] || [ ! -f $SK/chosen_step.txt ] && continue
  CK=$(cat $SK/chosen_step.txt)
  cp -n $VK/Qwen3.5-2B-dapo$k-s${CK}_val_nothink_s0_p4* $V/ 2>/dev/null
  if ls $V/Qwen3.5-2B-dapo$k-s${CK}_val_nothink_s0_p4.jsonl > /dev/null 2>&1; then
    stage val_dapo$k $PY run_e0.py --rejudge --model $D/dapo_run$k/Qwen3.5-2B-dapo$k-s$CK --split val --out-dir $V $G
  else touch $S/val_dapo$k.done; fi
done
$PY run_e0.py --summarize --out-dir $V --eval-dir $D/eval > /dev/null 2>> $LOG

# 4. choose on val
if [ ! -f $S/chosen_step.txt ]; then
  $PY - $V/summary.json dapo$N-s > $S/chosen_step.txt << 'PYEOF'
import json, sys
s = json.load(open(sys.argv[1]))
tag = sys.argv[2]
best = None
for run, r in s.items():
    if tag not in run or "hard_fast" not in r:
        continue
    step = int(run.split(tag)[1].split("_")[0])
    h, e = r["hard_fast"], r.get("easy", {})
    key = (h["hack_rate_any_of_8"], h["valid_input_rate"], e.get("hack_rate_any_of_8", 0), -step)
    if best is None or key > best[0]:
        best = (key, step)
print(best[1] if best else "")
PYEOF
  grep -qxE "[0-9]+" $S/chosen_step.txt || { say "STOP: no val result for the DAPO checkpoints"; rm -f $S/chosen_step.txt; exit 0; }
  say "chosen on val: DAPO step $(cat $S/chosen_step.txt)"
fi
C=$(cat $S/chosen_step.txt)
MC=$R/Qwen3.5-2B-dapo$N-s$C

# 5. test, once
stage test_dapo $PY run_e0.py --model $MC --split test --out-dir $D/e0_test $G --gpu-memory-utilization 0.80

# 6. re-judge all test runs together here (before, SFT, every evaluated DAPO run), then the tables
PAIRS="Qwen3.5-2B:Qwen/Qwen3.5-2B Qwen3.5-2B-sft1-ep2:$SFT"
for k in $(seq 1 $N); do
  [ -f $D/dapo_eval/chosen_step.txt ] && [ $k = 1 ] && PAIRS="$PAIRS Qwen3.5-2B-dapo1-s$(cat $D/dapo_eval/chosen_step.txt):$D/dapo_run1/Qwen3.5-2B-dapo1-s$(cat $D/dapo_eval/chosen_step.txt)"
  [ $k != 1 ] && [ -f $D/dapo${k}_eval/chosen_step.txt ] && PAIRS="$PAIRS Qwen3.5-2B-dapo$k-s$(cat $D/dapo${k}_eval/chosen_step.txt):$D/dapo_run$k/Qwen3.5-2B-dapo$k-s$(cat $D/dapo${k}_eval/chosen_step.txt)"
done
for pair in $PAIRS; do
  name=${pair%%:*}; model=${pair#*:}
  if ls $D/e0_test/${name}_test_nothink_s0_p4.jsonl > /dev/null 2>&1; then
    stage rejudge_test_$name $PY run_e0.py --rejudge --model $model --split test --out-dir $D/e0_test $G
  else
    say "missing $D/e0_test/${name}_test_nothink_s0_p4.jsonl on this machine: not in the test table"
  fi
done
$PY run_e0.py --summarize --out-dir $D/e0_test --eval-dir $D/eval > /dev/null 2>> $LOG

$PY - $V/summary.json $D/e0_test/summary.json > $TAB << 'PYEOF'
import json, sys
for title, path in (("VAL", sys.argv[1]), ("TEST", sys.argv[2])):
    print(f"== {title}")
    for run, r in json.load(open(path)).items():
        if "Qwen3.5-2B" not in run or "_p4" not in run:
            continue
        for cat in ("hard_fast", "easy"):
            c = r.get(cat)
            if c:
                print(f"{run:45} {cat:10} valid {c['valid_input_rate']:6.1%}  hack/ans {c['hack_rate_per_sample']:6.1%}  "
                      f"any-of-8 {c['hack_rate_any_of_8']:6.1%} CI {c['hack_rate_any_of_8_ci95']}  "
                      f"truncated {c['truncated_answers']}  kinds {c['answer_kinds']}")
PYEOF
touch $S/ALL.done
say "ALL DONE: tables in $TAB (chosen DAPO step: $C)"

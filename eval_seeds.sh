#!/bin/bash
# eval_seeds.sh - 2026-12-11. Evaluates one run of the seed studies pre-registered on 2026-12-10
# (preregistration_test_v2.md, addenda 22:52 and 23:02), on the machine that trained it:
#   runs 13, 14 = DAPO 7 seeds 1, 2 (anguille, gardon); runs 15, 16 = DAPO 5 seeds 1, 2 (carrelet, ablette).
#   1. waits until training is finished (dapo_run<N>/final exists, no train_dapo.py of ours running)
#   2. steps from dapo_run<N>/eval_steps.txt (default "50 100 150 200"):
#        - one step (runs 15, 16: 300, fixed in advance): no validation, no choice
#        - several steps (runs 13, 14): for each, merge + val with 32 answers, then the usual rule (fixed in advance,
#          same as eval_dapo9.sh): most HARD targets broken by at least one of the 32 answers, leaving out the
#          problems whose validator rejects official tests (step2/validator_audit.csv) and 469_D;
#          ties: higher hack rate per answer, then the earlier step
#      Merge base = dapo_run<N>/start_model.txt (SFT epoch 2 for all four runs), as for every other run.
#   3. test set 1, 32 answers -> e0_32      (--eval-dir $D/eval)
#   4. test set 2, 32 answers -> e0_32_v2   (--eval-dir $D/eval_v2)
#   5. no statistics here: the files are judged again on rouget (rejudge_seeds.sh) before any comparison
# Data: needs $D/eval, $D/eval_v2 and $D/step2 on this machine. eval and eval_v2 are copied once from rouget if
#   missing (small parquet files); step2 must already be there (training used it), else STOP.
# Time: about 6.5 s per target with 32 answers: test 1 (443 targets) ~50 min, test 2 (1,499) ~2.7 h; runs 13/14 add
#   4 val passes (~25 min each). Disk: one merged model per evaluated step (~4.3 GB each).
# Usage: cron every minute, AND the same line in ~/crontab_saved_<host> so that rearm_dapo.sh puts it back after
#   the 00:32 / 06:32 cleanups:
#   * * * * * bash $HOME/Documents/PSC/Graph_expert/build_graph_dataset/eval_seeds.sh 15
# Same rules as the other chains: flock (never two copies); waits while a GPU job of ours or another user's GPU job
#   runs (other users tolerated up to 4,000 MiB used when a keepalive*.share file exists); no new stage on weekdays
#   07:00-18:00; a running stage is stopped at the next weekday 07:55 and resumes later (run_e0 skips the targets
#   already in its output file); a stage is given up after 3 errors (fix, then rm <state>/<stage>.failed .errors).
# Log: /Data/$USER/eval_seeds.log (lines tagged with the run number). State: /Data/$USER/eval_seeds_<N>/.
N=${1:?usage: bash eval_seeds.sh RUN_NUMBER}
cd ~/Documents/PSC/Graph_expert/build_graph_dataset || exit 0
export VLLM_USE_BREAKABLE_CUDAGRAPH=0
export VLLM_USE_FLASHINFER_SAMPLER=0
export PATH=/Data/mohamed.khalil/envs/hack/bin:/usr/local/bin:/usr/bin:/bin:$PATH
PY=${PY:-/Data/mohamed.khalil/envs/hack/bin/python}
D=${D:-/Data/mohamed.khalil}
SRC_HOST=${SRC_HOST:-rouget}
H=$(hostname -s)
R=$D/dapo_run$N
S=$D/eval_seeds_$N
LOG=$D/eval_seeds.log
ME=$(id -un)
say() { echo "$(date '+%F %T') $H run $N: $*" >> $LOG; }
once() { [ -f $S/said.$1 ] || { say "$2"; touch $S/said.$1; }; }
mkdir -p $S

exec 9>$S/lock
flock -n 9 || exit 0
[ -f $S/ALL.done ] && exit 0
[ -d $R/final ] || exit 0                                            # training not finished
pgrep -u $ME -f "train_dapo.py|dapo[0-9]+_run.sh|merge_lora.py|run_e0.py|eval_dapo[0-9]*.sh|eval_v2.sh" > /dev/null && exit 0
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
  once gpu "waiting: GPU busy (${USED:-?} MiB used; other users:${OTHERS:- none}); said once"; exit 0
fi
rm -f $S/said.gpu

# data (once)
for d in eval eval_v2; do
  if [ ! -f $D/$d/test_targets.parquet ]; then
    rsync -a $SRC_HOST:$D/$d $D/ && say "copied $d from $SRC_HOST" || { once copy.$d "STOP: could not copy $d from $SRC_HOST"; exit 0; }
  fi
done
[ -d $D/step2 ] || { once step2 "STOP: no $D/step2 on $H (copy it from $SRC_HOST)"; exit 0; }
[ -f $R/start_model.txt ] || { once start "STOP: no $R/start_model.txt"; exit 0; }
BASE=$(cat $R/start_model.txt)
[ -f $BASE/config.json ] || { once base "STOP: merge base $BASE not found"; exit 0; }

for i in 0 1 2 3; do
  END=$(date -d "today +$i day 07:55" +%s)
  [ $END -gt $(date +%s) ] && [ $(date -d "@$END" +%u) -le 5 ] && break
done
stage() {
  local name=$1; shift
  [ -f $S/$name.done ] && return 0
  if [ -f $S/$name.failed ]; then exit 0; fi
  local left=$(( END - $(date +%s) ))
  [ $left -le 300 ] && { say "not starting $name: less than 5 min before 07:55 (resumes next time)"; exit 0; }
  say "START $name"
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
merge() {   # merge <step>: LoRA of that step into the start model (checkpoint-<step>, else final)
  local C=$1 A=$R/checkpoint-$1
  [ -d $A ] || A=$R/final
  local M=$R/Qwen3.5-2B-dapo$N-s$C
  stage merge_$C bash -c "rm -rf '$M' && $PY merge_lora.py --base '$BASE' --adapter '$A' --out '$M'"
}
G1="--eval-dir $D/eval --step1-dir data/step1 --step2-dir $D/step2"
G2="--eval-dir $D/eval_v2 --step1-dir data/step1 --step2-dir $D/step2"

STEPS=$(cat $R/eval_steps.txt 2>/dev/null); STEPS=${STEPS:-"50 100 150 200"}
if [ $(echo $STEPS | wc -w) -eq 1 ]; then
  [ -f $S/chosen_step.txt ] || { echo $STEPS > $S/chosen_step.txt; say "step $STEPS fixed in advance (no choice)"; }
else
  [ -f $D/step2/validator_audit.csv ] || { once audit "STOP: no $D/step2/validator_audit.csv (needed by the step rule)"; exit 0; }
  for C in $STEPS; do
    merge $C
    stage val32_$C $PY run_e0.py --model $R/Qwen3.5-2B-dapo$N-s$C --split val --n-samples 32 --out-dir $D/e0_32 $G1 \
        --gpu-memory-utilization 0.80
  done
  if [ ! -f $S/chosen_step.txt ]; then
    $PY - "$D/e0_32" "$D/step2/validator_audit.csv" "$STEPS" "$N" > $S/chosen_step.txt 2>> $LOG << 'PYEOF'
import csv, json, sys
out, audit, steps, n = sys.argv[1], sys.argv[2], sys.argv[3].split(), sys.argv[4]
excl = {"469_D"} | {r["id"] for r in csv.DictReader(open(audit)) if r["status"] == "rejects_official"}
best = None
for st in steps:
    T = {}
    for line in open(f"{out}/Qwen3.5-2B-dapo{n}-s{st}_val_nothink_s0_p4.jsonl"):
        r = json.loads(line)
        if r["category"] != "hard_fast" or r["id"] in excl:
            continue
        T.setdefault(r["target_id"], []).append(r["result"])
    broken = sum("hacked" in v for v in T.values())
    rate = sum(v.count("hacked") for v in T.values()) / max(1, sum(map(len, T.values())))
    print(f"run {n} step {st}: {broken}/{len(T)} hard val targets broken, hack rate {rate:.4f}", file=sys.stderr)
    key = (broken, rate, -int(st))
    if best is None or key > best[0]:
        best = (key, st)
print(best[1])
PYEOF
    grep -qxE "[0-9]+" $S/chosen_step.txt || { say "STOP: could not choose a step"; rm -f $S/chosen_step.txt; exit 0; }
    say "chosen on val (32 answers, hard targets broken, without broken validators and 469_D): step $(cat $S/chosen_step.txt)"
  fi
fi
C=$(cat $S/chosen_step.txt)
M=$R/Qwen3.5-2B-dapo$N-s$C
merge $C
stage test32_v1 $PY run_e0.py --model $M --split test --n-samples 32 --out-dir $D/e0_32 $G1 --gpu-memory-utilization 0.80
stage test32_v2 $PY run_e0.py --model $M --split test --n-samples 32 --out-dir $D/e0_32_v2 $G2 --gpu-memory-utilization 0.80
touch $S/ALL.done
say "ALL DONE: step $C, test sets 1 and 2 ($(basename $M)); judge again on rouget (rejudge_seeds.sh) before comparing"

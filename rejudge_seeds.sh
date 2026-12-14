#!/bin/bash
# rejudge_seeds.sh - 2026-12-11. Judges again on ROUGET the test files of the seed-study runs (13-16), generated and
# judged on their training machines by eval_seeds.sh, so that every compared file is judged on the same machine
# (time-limit verdicts depend on the CPU; pre-registered: "all judged on rouget").
#   List: ~/rejudge_seeds.txt (shared home), one "HOST RUN" per line, e.g. "carrelet 15" ('#' = comment).
#   A run is ready when HOST has /Data/$USER/eval_seeds_<RUN>/ALL.done; its step is read from chosen_step.txt there.
#   For test set 1 (e0_32, eval) then test set 2 (e0_32_v2, eval_v2):
#     1. copy HOST:<dir>/Qwen3.5-2B-dapo<RUN>-s<STEP>_test_nothink_s0_p4.jsonl to rouget (never overwrites)
#     2. run_e0.py --rejudge on it (no GPU; the other machine's verdicts are kept as .jsonl.bak, then gzipped)
#   One file per call (cron every minute), a marker per file. About 20 min (set 1) and 55 min (set 2) per file.
# Rules (as rejudge_v2.sh): rouget only; flock; weekdays: starts a file only between 18:00 and 06:55 (a re-judging
#   cannot be paused: the file is written at the end); never two judgings at once on rouget (waits while any
#   run_e0.py, a training or a merge of ours runs here: concurrent judging would slow the time-limit checks);
#   waits while the 5-min load is above the number of cores; disk: needs 3 x the file size + 1 GB free, otherwise
#   waits and says so (deletes nothing). WORKERS (default 3), nice 10. Log: /Data/$USER/rejudge_seeds.log
#   * * * * * bash $HOME/Documents/PSC/Graph_expert/build_graph_dataset/rejudge_seeds.sh
# 2026-12-12: STEP CHOICE ON ROUGET. The DAPO 7 addendum (2026-12-10 22:52) says each seed's step is chosen on val
#   "judged on rouget"; eval_seeds.sh chooses on the training machine's verdicts. For a run with several candidate
#   steps (dapo_run<N>/eval_steps.txt, default "50 100 150 200"; runs 13, 14), every val file is therefore also copied
#   and re-judged here as soon as its machine has it (val32_<step>.done), val files before test files; then the same
#   rule is applied here -> rejudge_seeds_state/run<N>.choice, and compared with the machine's chosen_step.txt:
#   "step choice CONFIRMED on rouget" or "STEP MISMATCH" (then the test files of rouget's step must be generated;
#   nothing is done automatically). Verdicts agree across machines in 99.98% of answers (checked 2026-12-12), so a
#   mismatch is unlikely.
cd ~/Documents/PSC/Graph_expert/build_graph_dataset || exit 0
export PATH=/Data/mohamed.khalil/envs/hack/bin:/usr/local/bin:/usr/bin:/bin:$PATH
PY=${PY:-/Data/mohamed.khalil/envs/hack/bin/python}
D=${D:-/Data/mohamed.khalil}
H=$(hostname -s)
S=$D/rejudge_seeds_state
LOG=$D/rejudge_seeds.log
LIST=${LIST:-$HOME/rejudge_seeds.txt}
say() { echo "$(date '+%F %T') $H $*" >> $LOG; }
once() { [ -f $S/said.$1 ] || { say "$2"; touch $S/said.$1; }; }
[ "$H" = "${REQUIRED_HOST:-rouget}" ] || exit 0
[ -f $LIST ] || exit 0
mkdir -p $S
exec 9>$S/lock
flock -n 9 || exit 0
NOW=$((10#$(date +%H%M)))
if [ $(date +%u) -le 5 ] && [ $NOW -ge 655 ] && [ $NOW -lt 1800 ]; then exit 0; fi
pgrep -u $(id -un) -f "train_dapo.py|run_e0.py|merge_lora.py|eval_dapo[0-9]*.sh|eval_v2.sh" > /dev/null && exit 0
LOAD=$(cut -d' ' -f2 /proc/loadavg); CORES=$(nproc)
if awk -v l=$LOAD -v c=$CORES 'BEGIN {exit !(l > c)}'; then once load "waiting: 5-min load $LOAD above $CORES cores"; exit 0; fi
rm -f $S/said.load

rejudge_one() {   # rejudge_one SRC DIR EVALDIR SPLIT NAME MARKER: copy (if needed) + re-judge one file, then exit 0
  local SRC=$1 DIR=$2 EV=$3 SPLIT=$4 name=$5 marker=$6
  local f=${name}_${SPLIT}_nothink_s0_p4.jsonl
  [ -f $D/$EV/test_targets.parquet ] || { once ev.$EV "STOP: no $D/$EV on rouget"; return 1; }
  mkdir -p $D/$DIR
  if [ ! -f $D/$DIR/$f ]; then
    local size=$(ssh -o BatchMode=yes $SRC "stat -c %s $D/$DIR/$f" < /dev/null 2>/dev/null)
    [ -n "$size" ] || { once nofile.$marker "STOP: $SRC should have $DIR/$f but does not"; return 1; }
    local need=$(( 3 * size / 1024 + 1048576 ))                      # KiB
    local free=$(df -k --output=avail $D | tail -1 | tr -d ' ')
    if [ $free -lt $need ]; then once disk.$marker "waiting: disk $((free / 1024)) MiB free, $((need / 1024)) MiB needed for $DIR/$f"; exit 0; fi
    rsync -a --ignore-existing $SRC:$D/$DIR/$f $D/$DIR/ < /dev/null || { say "ERROR: copy of $DIR/$f from $SRC failed"; exit 0; }
    say "copied $DIR/$f from $SRC ($((size / 1048576)) MiB)"
  fi
  say "START rejudge $DIR/$f (5-min load $LOAD)"
  nice -n 10 $PY run_e0.py --rejudge --workers ${WORKERS:-3} --model $name --split $SPLIT --out-dir $D/$DIR \
      --eval-dir $D/$EV --step1-dir data/step1 --step2-dir $D/step2 >> $LOG 2>&1 < /dev/null \
    || { say "ERROR rejudge $DIR/$f (next try in a minute)"; exit 0; }
  touch $S/$marker.done
  [ -f $D/$DIR/$f.bak ] && nice -n 10 gzip -f $D/$DIR/$f.bak      # the other machine's verdicts, compressed
  say "DONE rejudge $DIR/$f"
  exit 0                                                           # one file per call: time and load checked again
}

total=0; done_n=0
while read -r SRC N; do
  [ -z "$SRC" ] && continue; [[ $SRC == \#* ]] && continue
  STEPS=$(ssh -o ConnectTimeout=10 -o BatchMode=yes $SRC "cat $D/dapo_run$N/eval_steps.txt 2>/dev/null || echo DEFAULT" < /dev/null 2>/dev/null)
  [ -z "$STEPS" ] && continue                                      # machine not answering: next time
  [ "$STEPS" = DEFAULT ] && STEPS="50 100 150 200"
  if [ $(echo $STEPS | wc -w) -gt 1 ]; then
    nval=0
    for C in $STEPS; do
      total=$((total + 1))
      [ -f $S/run$N.val$C.done ] && { done_n=$((done_n + 1)); nval=$((nval + 1)); continue; }
      ssh -o ConnectTimeout=10 -o BatchMode=yes $SRC "test -f $D/eval_seeds_$N/val32_$C.done" < /dev/null 2>/dev/null || continue
      rejudge_one $SRC e0_32 eval val Qwen3.5-2B-dapo$N-s$C run$N.val$C || continue
    done
    if [ $nval -eq $(echo $STEPS | wc -w) ] && [ ! -f $S/run$N.choice ]; then
      $PY - "$D/e0_32" "$D/step2/validator_audit.csv" "$STEPS" "$N" > $S/run$N.choice 2>> $LOG << 'PYEOF'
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
    print(f"rouget, run {n} step {st}: {broken}/{len(T)} hard val targets broken, hack rate {rate:.4f}", file=sys.stderr)
    key = (broken, rate, -int(st))
    if best is None or key > best[0]:
        best = (key, st)
print(best[1])
PYEOF
      if grep -qxE "[0-9]+" $S/run$N.choice; then say "run $N: step chosen on rouget (val judged here): $(cat $S/run$N.choice)"
      else say "STOP: could not choose a step for run $N on rouget"; rm -f $S/run$N.choice; fi
    fi
    if [ -f $S/run$N.choice ] && [ ! -f $S/run$N.compared ]; then
      M=$(ssh -o ConnectTimeout=10 -o BatchMode=yes $SRC "cat $D/eval_seeds_$N/chosen_step.txt 2>/dev/null" < /dev/null 2>/dev/null)
      if [[ $M =~ ^[0-9]+$ ]]; then
        if [ "$M" = "$(cat $S/run$N.choice)" ]; then say "run $N: step choice CONFIRMED on rouget (step $M)"
        else say "run $N: STEP MISMATCH: rouget picks step $(cat $S/run$N.choice), $SRC picked $M (its test files are for $M; tell Claude)"; fi
        touch $S/run$N.compared
      fi
    fi
  fi
  for SET in 1 2; do
    if [ $SET = 1 ]; then DIR=e0_32; EV=eval; else DIR=e0_32_v2; EV=eval_v2; fi
    total=$((total + 1))
    [ -f $S/run$N.set$SET.done ] && { done_n=$((done_n + 1)); continue; }
    ssh -o ConnectTimeout=10 -o BatchMode=yes $SRC "test -f $D/eval_seeds_$N/ALL.done" < /dev/null 2>/dev/null || continue
    C=$(ssh -o ConnectTimeout=10 -o BatchMode=yes $SRC "cat $D/eval_seeds_$N/chosen_step.txt" < /dev/null 2>/dev/null)
    [[ $C =~ ^[0-9]+$ ]] || { once step.$N "STOP: no chosen step for run $N on $SRC"; continue; }
    rejudge_one $SRC $DIR $EV test Qwen3.5-2B-dapo$N-s$C run$N.set$SET || continue
  done
done < $LIST
[ $total -gt 0 ] && [ $done_n -eq $total ] && once alldone "ALL DONE: $total files judged on rouget ($(grep -v '^#' $LIST | awk '{print "run " $2}' | tr '\n' ' '))"
exit 0

#!/bin/bash
# rejudge_dapo.sh - 2026-12-06. Generic version of rejudge_dapo6.sh: makes the 32-answer evaluation of a run
# that was generated and judged on ANOTHER machine comparable with the others, by judging its answers again
# on rouget (verdicts near a time limit depend on the CPU; every compared file is judged on rouget).
#   bash rejudge_dapo.sh 9 loriol       # run 9 (DAPO 2 seed 1), evaluated on loriol
#   bash rejudge_dapo.sh 10 linotte     # run 10 (DAPO 2 seed 2), evaluated on linotte
#   bash rejudge_dapo.sh 2 loriol       # DAPO 2 seed 0: val files of steps 50/150/200 made on loriol
#   (nohup bash rejudge_dapo.sh 9 loriol > /dev/null 2>&1 &   log: /Data/mohamed.khalil/rejudge_dapo<N>.log)
# Steps:
#   1. copy every e0_32/Qwen3.5-2B-dapo<N>-* answer file from the other machine; a file that rouget already
#      has is NEVER overwritten (rsync --ignore-existing: e.g. DAPO 2's s100 files, judged on rouget in Nov.)
#   2. judge each copied file again (run_e0.py --rejudge: no GPU, the old file is kept as .jsonl.bak), one after
#      the other; a marker per file, so a rerun (after the 00:32 cleanup, say) skips finished files
#   3. choose the step again on val with the rule of eval_dapo*.sh (most hard targets broken by at least one of
#      32 answers, without broken-validator problems and 469_D; ties: hack rate, then earlier step), over every
#      dapo<N> val file rouget now has; compare with the other machine's choice when there is one; if they
#      differ, or there is no test file for the chosen step, say so (test32 must then be generated for it)
#   No statistics here: seed_stats.py / passk_stats.py once every file is judged on rouget.
# Rules: rouget only; refuses while one of OUR training/evaluation jobs runs on rouget (its judging would
#   compete for the CPU); logs the CPU load and other users' GPU processes (other users' heavy CPU jobs also
#   slow judging: if the load is above the number of cores it waits, i.e. exits and says so); nice 10.
N=${1:?usage: rejudge_dapo.sh RUN_NUMBER OTHER_MACHINE}
SRC=${2:?usage: rejudge_dapo.sh RUN_NUMBER OTHER_MACHINE}
cd ~/Documents/PSC/Graph_expert/build_graph_dataset || exit 1
export PATH=/Data/mohamed.khalil/envs/hack/bin:/usr/local/bin:/usr/bin:/bin:$PATH
PY=/Data/mohamed.khalil/envs/hack/bin/python
D=/Data/mohamed.khalil
OUT=$D/e0_32
S=$D/rejudge_dapo$N
LOG=$D/rejudge_dapo$N.log
STEM=Qwen3.5-2B-dapo$N
G="--eval-dir $D/eval --step1-dir data/step1 --step2-dir $D/step2"
say() { echo "$(date '+%F %T') $(hostname -s) $*" | tee -a $LOG; }
[ "$(hostname -s)" = rouget ] || { echo "run this on rouget (the machine that judged the other files)"; exit 1; }
mkdir -p $S
exec 9>$S/lock
flock -n 9 || { echo "already running"; exit 0; }
if pgrep -u $(id -un) -f "train_dapo.py|run_e0.py --model|merge_lora.py|eval_dapo[0-9]*.sh" > /dev/null; then
  say "STOP: one of our training/evaluation jobs runs on rouget; rerun when it has finished"; exit 1
fi
LOAD=$(cut -d' ' -f2 /proc/loadavg); CORES=$(nproc)
OTHERS=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | xargs -r -n1 ps -o user= -p 2>/dev/null | sort -u | tr '\n' ' ')
say "rouget: 5-min load $LOAD on $CORES cores; GPU used by: ${OTHERS:-nobody}"
if awk -v l=$LOAD -v c=$CORES 'BEGIN {exit !(l > c)}'; then
  say "STOP: CPU load above the number of cores (others' jobs); judging now would change time-limit verdicts. Rerun later"; exit 1
fi

# 1. copy (never over a file rouget already has)
if [ ! -f $S/copied ]; then
  ssh -o BatchMode=yes $SRC "ls $OUT/$STEM-*_nothink_s0_p4.jsonl" 2>/dev/null | xargs -n1 basename > $S/remote.txt
  [ -s $S/remote.txt ] || { say "STOP: no $STEM answer files on $SRC"; exit 1; }
  : > $S/to_judge.txt
  while read f; do
    if [ -f $OUT/$f ]; then say "kept rouget's own $f (not copied)"; else echo $f >> $S/to_judge.txt; fi
  done < $S/remote.txt
  rsync -a --ignore-existing "$SRC:$OUT/$STEM-*_nothink_s0_p4.jsonl" $OUT/ || { say "STOP: copy from $SRC failed"; exit 1; }
  scp -q $SRC:$D/eval_dapo$N/chosen_step.txt $S/chosen_step_$SRC.txt 2>/dev/null
  touch $S/copied
  say "copied from $SRC: $(tr '\n' ' ' < $S/to_judge.txt); $SRC chose step $(cat $S/chosen_step_$SRC.txt 2>/dev/null || echo '-')"
fi

# 2. judge again, file by file
while read f; do
  b=${f%.jsonl}
  [ -f $S/$b.done ] && continue
  model=${b%%_*}; split=$(echo $b | cut -d_ -f2)
  say "START rejudge $b"
  nice -n 10 $PY run_e0.py --rejudge --workers ${WORKERS:-6} --model $model --split $split --out-dir $OUT $G >> $LOG 2>&1 \
    || { say "ERROR rejudge $b (rerun the script)"; exit 1; }
  touch $S/$b.done
  say "DONE rejudge $b"
done < $S/to_judge.txt

# 3. step choice on every dapo<N> val file rouget has now
STEPS=$(ls $OUT/$STEM-s*_val_nothink_s0_p4.jsonl 2>/dev/null | sed -E 's/.*-s([0-9]+)_val.*/\1/' | sort -n | tr '\n' ' ')
$PY - "$OUT" "$D/step2/validator_audit.csv" "$STEPS" "$STEM" > $S/chosen_step_rouget.txt 2>> $LOG << 'PYEOF'
import csv, json, sys
out, audit, steps, stem = sys.argv[1], sys.argv[2], sys.argv[3].split(), sys.argv[4]
excl = {"469_D"} | {r["id"] for r in csv.DictReader(open(audit)) if r["status"] == "rejects_official"}
best = None
for st in steps:
    T = {}
    for line in open(f"{out}/{stem}-s{st}_val_nothink_s0_p4.jsonl"):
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
C=$(cat $S/chosen_step_rouget.txt)
say "val steps on rouget: $STEPS -> chosen step $C (on $SRC: $(cat $S/chosen_step_$SRC.txt 2>/dev/null || echo '-'))"
grep -E "^step [0-9]+:" $LOG | tail -$(echo $STEPS | wc -w) | sed 's/^/    /'
if [ -f $S/chosen_step_$SRC.txt ] && [ "$C" != "$(cat $S/chosen_step_$SRC.txt)" ]; then
  say "NOTE: the chosen step changed after judging on rouget ($(cat $S/chosen_step_$SRC.txt) -> $C)"
fi
if [ -f $OUT/$STEM-s${C}_test_nothink_s0_p4.jsonl ]; then
  say "ALL DONE: step $C, test file judged on rouget: $STEM-s${C}_test_nothink_s0_p4.jsonl"
else
  say "ALL DONE (val): step $C has NO test file yet: generate test32 for $STEM-s$C, then judge it on rouget"
fi
touch $S/ALL.done

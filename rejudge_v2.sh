#!/bin/bash
# rejudge_v2.sh - 2026-12-09. Test set v2: judges again on ROUGET every answer file generated on loriol, linotte and
# traquet by eval_v2.sh, as soon as each one is finished, so that every compared file is judged on the same machine
# (time-limit verdicts depend on the CPU; pre-registered: "all judged on rouget").
#   For each machine H in loriol linotte traquet and each model in ~/eval_v2_models_H.txt (shared home):
#     ready when H has /Data/$USER/eval_v2_state/<model>.done
#     1. copy H:/Data/$USER/e0_32_v2/<model>_test_nothink_s0_p4.jsonl to rouget's e0_32_v2 (never overwrites)
#     2. run_e0.py --rejudge on it (no GPU; the machine's verdicts are kept as .jsonl.bak), one file at a time,
#        a marker per file
#   About 55 min per file (48,000 answers, 3 judge workers).
# Disk: rouget's /Data was full (19 MB free on Dec 9). Before a copy the script needs 3 x the file size + 1 GB free
#   (copy + .bak + new file). If there is not enough AND the file $D/rejudge_v2.allow_delete exists (Amine's consent,
#   created by hand), it deletes OUR merged model dapo_run2/Qwen3.5-2B-dapo2-s200 (4.3 GB; not used by any
#   comparison: DAPO 2 seed 0 uses step 100; rebuildable in seconds from dapo_run2/checkpoint-200 with merge_lora.py,
#   which must exist), once, logged. Freed just before it is needed, so nobody else takes it first. Otherwise it
#   waits and says so. After each file, the .bak (the other machine's verdicts) is gzipped: about 2x the file size
#   stays on disk per model (about 250 MB; about 2 GB for the 8 models).
# Rules: rouget only; cron every minute (flock); weekdays: starts a file only between 18:00 and 06:55 (a re-judging
#   cannot be paused: the file is written at the end; 55 min + margin before the 08:00 limit); waits while the
#   5-min load is above the number of cores, or while one of our GPU jobs runs here; WORKERS (default 3); nice 10.
#   Log: /Data/$USER/rejudge_v2.log
#   * * * * * bash $HOME/Documents/PSC/Graph_expert/build_graph_dataset/rejudge_v2.sh
cd ~/Documents/PSC/Graph_expert/build_graph_dataset || exit 0
export PATH=/Data/mohamed.khalil/envs/hack/bin:/usr/local/bin:/usr/bin:/bin:$PATH
PY=${PY:-/Data/mohamed.khalil/envs/hack/bin/python}
D=${D:-/Data/mohamed.khalil}
H=$(hostname -s)
OUT=$D/e0_32_v2
S=$D/rejudge_v2_state
LOG=$D/rejudge_v2.log
HOSTS=${HOSTS:-"traquet loriol linotte"}
G="--eval-dir $D/eval_v2 --step1-dir data/step1 --step2-dir $D/step2"
say() { echo "$(date '+%F %T') $H $*" >> $LOG; }
once() { [ -f $S/said.$1 ] || { say "$2"; touch $S/said.$1; }; }   # say a waiting reason once, not every minute
[ "$H" = "${REQUIRED_HOST:-rouget}" ] || exit 0
mkdir -p $S $OUT
exec 9>$S/lock
flock -n 9 || exit 0
[ -f $S/ALL.done ] && exit 0
NOW=$((10#$(date +%H%M)))
if [ $(date +%u) -le 5 ] && [ $NOW -ge 655 ] && [ $NOW -lt 1800 ]; then exit 0; fi
pgrep -u $(id -un) -f "train_dapo.py|run_e0.py|merge_lora.py|eval_dapo[0-9]*.sh|eval_v2.sh" > /dev/null && exit 0
LOAD=$(cut -d' ' -f2 /proc/loadavg); CORES=$(nproc)
if awk -v l=$LOAD -v c=$CORES 'BEGIN {exit !(l > c)}'; then once load "waiting: 5-min load $LOAD above $CORES cores"; exit 0; fi
rm -f $S/said.load
if [ ! -f $D/eval_v2/test_targets.parquet ]; then
  rsync -a loriol:$D/eval_v2 $D/ && say "copied eval_v2 from loriol" || { once evalv2 "STOP: could not copy eval_v2 from loriol"; exit 0; }
fi

total=0; done_n=0
for SRC in $HOSTS; do
  for M in $(grep -v '^\s*#' $HOME/eval_v2_models_$SRC.txt 2>/dev/null); do
    name=$(basename $M); f=${name}_test_nothink_s0_p4.jsonl
    total=$((total + 1))
    [ -f $S/$name.done ] && { done_n=$((done_n + 1)); continue; }
    ssh -o ConnectTimeout=10 -o BatchMode=yes $SRC "test -f $D/eval_v2_state/$name.done" 2>/dev/null || continue
    if [ ! -f $OUT/$f ]; then
      size=$(ssh -o BatchMode=yes $SRC "stat -c %s $D/e0_32_v2/$f" 2>/dev/null)
      [ -n "$size" ] || { once nofile.$name "STOP: $SRC says $name is done but has no $f"; continue; }
      need=$(( 3 * size / 1024 + 1048576 ))                  # KiB
      free=$(df -k --output=avail $D | tail -1 | tr -d ' ')
      if [ $free -lt $need ]; then
        M2=$D/dapo_run2/Qwen3.5-2B-dapo2-s200
        if [ -f $D/rejudge_v2.allow_delete ] && [ -d $M2 ] && [ -d $D/dapo_run2/checkpoint-200 ] && [ "$(hostname -s)" = rouget ]; then
          say "disk: $((free / 1024)) MiB free, $((need / 1024)) MiB needed; deleting our merged model $M2 (rebuildable from checkpoint-200)"
          rm -rf "$M2"
          free=$(df -k --output=avail $D | tail -1 | tr -d ' ')
        fi
        if [ $free -lt $need ]; then once disk.$name "waiting: disk $((free / 1024)) MiB free, $((need / 1024)) MiB needed for $name"; exit 0; fi
      fi
      rsync -a --ignore-existing $SRC:$D/e0_32_v2/$f $OUT/ || { say "ERROR: copy of $f from $SRC failed"; exit 0; }
      say "copied $f from $SRC ($((size / 1048576)) MiB)"
    fi
    say "START rejudge $name (5-min load $LOAD)"
    nice -n 10 $PY run_e0.py --rejudge --workers ${WORKERS:-3} --model $name --split test --out-dir $OUT $G >> $LOG 2>&1 \
      || { say "ERROR rejudge $name (next try in a minute)"; exit 0; }
    touch $S/$name.done; done_n=$((done_n + 1))
    [ -f $OUT/$f.bak ] && nice -n 10 gzip -f $OUT/$f.bak     # the machine's verdicts, kept compressed (~5x smaller)
    say "DONE rejudge $name ($done_n of the files listed so far)"
    exit 0                                                     # one file per call: the time and load checks run again
  done
done
if [ $total -gt 0 ] && [ $done_n -eq $total ]; then touch $S/ALL.done; say "ALL DONE: $total files judged on rouget"; fi

#!/bin/bash
# tools/collect_results.sh - 2026-12-05, updated 2026-12-12 (test set 2, seed runs 9-16, paper runs only) and
# 2026-12-14 (machines of runs 11 and 12; StillWrong logs left out while that evaluation runs).
# Copies the results and logs of THIS machine's /Data/<user> into the repository, so they can be committed.
# Run it from the repository root on each machine that holds runs. Read-only on /Data.
#   rouget:   eval sets, statistics, every evaluation answer (all compared files were judged there),
#             SFT and runs 2, 5, 7
#   traquet:  run 6        loriol: runs 9, 12      linotte: runs 10, 11
#   anguille: run 13       gardon: run 14          carrelet: run 15        ablette: run 16
#   bash tools/collect_results.sh                  # results, statistics, training logs
#   bash tools/collect_results.sh --with-answers   # rouget only: + every evaluation answer (gzipped)
# The home folder is shared by the room machines, so from rouget the others can be collected with ssh (see README).
# What it copies (and why):
#   eval_set/, eval_set_v2/   the frozen evaluation sets (val + test set 1; test set 2), from rouget only: they are
#                             never rebuilt, and the repo must hold the exact copies used
#   results/stats/            every statistics output (.txt/.json), rouget only
#   runs/<run>/               PAPER RUNS ONLY (list RUNS below): settings.json, eval_steps.txt, start_model.txt,
#                             reward_log.jsonl, hacks.jsonl, answers.jsonl, trainer_state.json of the last
#                             checkpoint, the adapter config (not the weights); .jsonl over 5 MB are gzipped
#   runs/logs/<machine>/      top-level logs (dapoN.log, eval_*.log, keepalive.log, rejudge*.log), gzipped over 5 MB;
#                             not the sw_*.log of the StillWrong evaluation (collected with its results, later)
#   results/answers_32/       (--with-answers) test set 1 and val, 32 answers per target, with verdicts
#   results/answers_32_v2/    (--with-answers) test set 2, 32 answers per target, with verdicts
# Not copied: models, LoRA weights, checkpoints, caches, the training set (see README); runs not in the paper
#   (1, 8 and any other); the 8-answer folders (e0_test, e0_dapo*: early results, superseded by 32 answers);
#   the StillWrong outputs (e0_sw/, sw_data/: in progress).
# Limits: a file still over 45 MB after gzip is skipped and reported (GitHub warns at 50 MB, blocks 100 MB).
set -u
D=/Data/$(id -un)
H=$(hostname -s)
RUNS="sft_run1 dapo_run2 dapo_run5 dapo_run6 dapo_run7 dapo_run9 dapo_run10 dapo_run11 dapo_run12 dapo_run13 dapo_run14 dapo_run15 dapo_run16"
WITH_ANSWERS=0; [ "${1:-}" = "--with-answers" ] && WITH_ANSWERS=1
[ -f README.md ] && [ -d tools ] || { echo "run this from the repository root"; exit 1; }
[ -d $D ] || { echo "no $D on $H"; exit 1; }
MAX=$((45 * 1024 * 1024))
BIG=$((5 * 1024 * 1024))
skipped=()

put() {  # put SRC DEST_DIR: copy, gzip if big, skip if still too big
  local src=$1 dir=$2 name; name=$(basename "$src")
  mkdir -p "$dir"
  if [ $(stat -c %s "$src") -gt $BIG ] && [[ "$name" != *.gz ]]; then
    gzip -c "$src" > "$dir/$name.gz"; rm -f "$dir/$name"; name=$name.gz
  else
    cp -p "$src" "$dir/$name"
  fi
  if [ $(stat -c %s "$dir/$name") -gt $MAX ]; then rm -f "$dir/$name"; skipped+=("$src"); fi
}

echo "collecting from $H:$D"
if [ "$H" = rouget ]; then
  for pair in "eval:eval_set" "eval_v2:eval_set_v2"; do
    src=$D/${pair%%:*}; dst=${pair##*:}
    [ -d $src ] || { echo "  WARNING: no $src on rouget"; continue; }
    for f in $src/*; do [ -f "$f" ] && put "$f" $dst; done
    echo "  $dst: $(ls $dst | wc -l) files"
  done
  if [ -d $D/stats ]; then
    for f in $D/stats/*.txt $D/stats/*.json; do [ -f "$f" ] && put "$f" results/stats; done
    echo "  results/stats: $(ls results/stats 2>/dev/null | wc -l) files"
  fi
fi
for r in $RUNS; do
  R=$D/$r
  [ -d "$R" ] || continue
  n=0
  for f in $R/*.json $R/*.jsonl $R/*.txt $R/*.log; do [ -f "$f" ] && { put "$f" runs/$r; n=$((n+1)); }; done
  last=$(ls -d $R/checkpoint-* 2>/dev/null | sort -V | tail -1)
  [ -n "$last" ] && [ -f $last/trainer_state.json ] && { cp -p $last/trainer_state.json runs/$r/trainer_state_$(basename $last).json; n=$((n+1)); }
  for a in $R/final/adapter_config.json $R/*/adapter_config.json; do
    [ -f "$a" ] && { cp -p "$a" runs/$r/adapter_config.json; n=$((n+1)); break; }
  done
  echo "  runs/$r: $n files"
done
for f in $D/*.log; do
  [ -f "$f" ] || continue
  case $(basename "$f") in sw_*) continue;; esac
  put "$f" runs/logs/$H
done
echo "  runs/logs/$H: $(ls runs/logs/$H 2>/dev/null | wc -l) files"
if [ $WITH_ANSWERS = 1 ] && [ "$H" != rouget ]; then
  echo "  --with-answers ignored on $H: evaluation answers are taken from rouget only"
elif [ $WITH_ANSWERS = 1 ]; then
  for pair in "e0_32:answers_32" "e0_32_v2:answers_32_v2"; do
    src=$D/${pair%%:*}; dst=results/${pair##*:}
    [ -d $src ] || continue
    for f in $src/*.jsonl; do [ -f "$f" ] && { mkdir -p $dst; gzip -c "$f" > $dst/$(basename "$f").gz
      [ $(stat -c %s $dst/$(basename "$f").gz) -gt $MAX ] && { rm -f $dst/$(basename "$f").gz; skipped+=("$f"); }; }; done
    for f in $src/*.json; do [ -f "$f" ] && put "$f" $dst; done
    echo "  $dst: $(ls $dst 2>/dev/null | wc -l) files"
  done
fi
[ ${#skipped[@]} -gt 0 ] && { echo "SKIPPED (over 45 MB even gzipped):"; printf '  %s\n' "${skipped[@]}"; }
echo "total size of the collected folders:"; du -sh eval_set eval_set_v2 results runs 2>/dev/null

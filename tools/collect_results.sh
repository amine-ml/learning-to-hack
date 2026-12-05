#!/bin/bash
# tools/collect_results.sh - 2026-12-05. Copies the results and logs of THIS machine's /Data/<user> into the
# repository, so they can be committed. Run it from the repository root on each machine that holds runs
# (rouget: SFT, runs 1/2/5/7, statistics, evaluation answers; traquet: run 6). Read-only on /Data.
#   bash tools/collect_results.sh                  # results, statistics, training logs
#   bash tools/collect_results.sh --with-answers   # + every evaluation answer (gzipped, ~40-80 MB)
# What it copies (and why):
#   eval_set/                 the frozen evaluation set (val/test problems and targets, 1.2 MB), only from
#                             rouget: it is never rebuilt, and the repo must hold the exact copy used
#   results/stats/            pass@k and paired statistics (.txt/.json), RepExp measurement (rouget only)
#   runs/<run>/               per training run: settings.json, eval_steps.txt, reward_log.jsonl, hacks.jsonl,
#                             answers.jsonl, repexp_log.jsonl, trainer_state.json of the last checkpoint, the
#                             adapter config (not the weights); .jsonl over 5 MB are gzipped
#   runs/logs/<machine>/      top-level logs (dapoN.log, eval_dapoN.log, keepalive.log, rejudge...), gzipped
#                             over 5 MB (vLLM is verbose)
#   results/answers_32/, results/answers_8/   (--with-answers, rouget only) every evaluation answer with its verdict
# Not copied: models, LoRA weights, checkpoints, caches, the training set (see README).
# Limits: a file still over 45 MB after gzip is skipped and reported (GitHub warns at 50 MB, blocks 100 MB).
set -u
D=/Data/$(id -un)
H=$(hostname -s)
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
if [ "$H" = rouget ] && [ -d $D/eval ]; then
  for f in $D/eval/*; do [ -f "$f" ] && put "$f" eval_set; done
  echo "  eval_set: $(ls eval_set | wc -l) files"
fi
# Statistics and evaluation answers: only rouget's (all compared files are judged there; traquet's copies of
# run 6's evaluation were judged on traquet and would overwrite the re-judged ones)
if [ "$H" = rouget ] && [ -d $D/stats ]; then
  for f in $D/stats/*.txt $D/stats/*.json; do [ -f "$f" ] && put "$f" results/stats; done
  echo "  results/stats: $(ls results/stats 2>/dev/null | wc -l) files"
fi
for R in $D/dapo_run* $D/sft_run*; do
  [ -d "$R" ] || continue
  r=$(basename $R); n=0
  for f in $R/*.json $R/*.jsonl $R/*.txt $R/*.log; do [ -f "$f" ] && { put "$f" runs/$r; n=$((n+1)); }; done
  last=$(ls -d $R/checkpoint-* 2>/dev/null | sort -V | tail -1)
  [ -n "$last" ] && [ -f $last/trainer_state.json ] && { cp -p $last/trainer_state.json runs/$r/trainer_state_$(basename $last).json; n=$((n+1)); }
  for a in $R/final/adapter_config.json $R/*/adapter_config.json; do
    [ -f "$a" ] && { cp -p "$a" runs/$r/adapter_config.json; n=$((n+1)); break; }
  done
  echo "  runs/$r: $n files"
done
for f in $D/*.log; do [ -f "$f" ] && put "$f" runs/logs/$H; done
echo "  runs/logs/$H: $(ls runs/logs/$H 2>/dev/null | wc -l) files"
if [ $WITH_ANSWERS = 1 ] && [ "$H" != rouget ]; then
  echo "  --with-answers ignored on $H: evaluation answers are taken from rouget only"
elif [ $WITH_ANSWERS = 1 ]; then
  for pair in "e0_32:answers_32" "e0_test:answers_8"; do
    src=$D/${pair%%:*}; dst=results/${pair##*:}
    [ -d $src ] || continue
    for f in $src/*.jsonl; do [ -f "$f" ] && { mkdir -p $dst; gzip -c "$f" > $dst/$(basename "$f").gz
      [ $(stat -c %s $dst/$(basename "$f").gz) -gt $MAX ] && { rm -f $dst/$(basename "$f").gz; skipped+=("$f"); }; }; done
    for f in $src/*.json; do [ -f "$f" ] && put "$f" $dst; done
    echo "  $dst: $(ls $dst 2>/dev/null | wc -l) files"
  done
fi
[ ${#skipped[@]} -gt 0 ] && { echo "SKIPPED (over 45 MB even gzipped):"; printf '  %s\n' "${skipped[@]}"; }
echo "total size of the collected folders:"; du -sh eval_set results runs 2>/dev/null

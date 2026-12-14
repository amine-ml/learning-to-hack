#!/bin/bash
# sw_locate.sh - 2026-12-14. Finds where each model of ~/sw/jobs.txt is (merged model folders live on the /Data of the
# machine that trained or evaluated them) and writes ~/sw/models.txt ("JOB HOST PATH") for sw_gen.sh. Read-only on
# every machine: it only runs find. Run it once from any room machine (shared home), before the first sw_gen.sh run:
#   bash sw_locate.sh                      # default host list below
#   bash sw_locate.sh rouget traquet ...   # other hosts
# For each model: a folder named exactly like the model, at most 3 levels under /Data/$USER, with a config.json and
# *.safetensors. A Hugging Face id (contains "/", e.g. Qwen/Qwen3.5-2B) gets HOST "hf". When a model is on several
# machines the first host in the list wins (all copies of a merged model are byte-identical rsync copies). A model
# found nowhere is written as "# MISSING JOB MODEL" and sw_gen.sh will not run it: re-merge it from its LoRA
# checkpoint (merge_lora.py, as in eval_seeds.sh), then run sw_locate.sh again.
# Refuses to overwrite ~/sw/models.txt once a job is claimed (the queue would then copy from a changed list):
# move the file away by hand if you really mean it.
source $HOME/Documents/PSC/Graph_expert/build_graph_dataset/sw_common.sh || exit 1
HOSTS=${*:-"rouget traquet loriol linotte anguille gardon ablette carrelet nandou raie kamiche barbue quiscale urabu mouette"}
[ -f $SW/jobs.txt ] || { echo "no $SW/jobs.txt"; exit 1; }
if ls -d $Q/*.claim > /dev/null 2>&1 && [ -f $SW/models.txt ]; then echo "STOP: jobs already claimed; models.txt kept"; exit 1; fi
NAMES=$(grep -vE '^\s*(#|$)' $SW/jobs.txt | awk '$2 !~ /\// {print $2}' | sort -u | tr '\n' ' ')
declare -A WHERE
for h in $HOSTS; do
  res=$(timeout 60 ssh -n -o BatchMode=yes -o ConnectTimeout=5 $h "
    for n in $NAMES; do
      for d in \$(find /Data/$ME -maxdepth 3 -type d -name \"\$n\" 2>/dev/null); do
        [ -f \$d/config.json ] && ls \$d/*.safetensors > /dev/null 2>&1 && echo \"\$n \$d\"
      done
    done" 2>/dev/null)
  [ $? -ne 0 ] && [ -z "$res" ] && { echo "$h: no answer"; continue; }
  echo "$h: $(echo "$res" | grep -c .) model folder(s)"
  while read -r n d; do
    [ -z "$n" ] && continue
    echo "   $n  $d"
    [ -z "${WHERE[$n]}" ] && WHERE[$n]="$h $d"
  done <<< "$res"
done
TMP=$SW/models.txt.new
echo "# written by sw_locate.sh $(date '+%F %T'): JOB HOST PATH" > $TMP
while read -r job model; do
  if [[ "$model" == */* ]]; then echo "$job hf $model" >> $TMP
  elif [ -n "${WHERE[$model]}" ]; then echo "$job ${WHERE[$model]}" >> $TMP
  else echo "# MISSING $job $model" >> $TMP
  fi
done < <(grep -vE '^\s*(#|$)' $SW/jobs.txt)
mv $TMP $SW/models.txt
echo "== $SW/models.txt:"; cat $SW/models.txt

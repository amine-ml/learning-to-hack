#!/bin/bash
# eval_dapo2_seed0.sh - 2026-12-06. DAPO 2 seed 0 (run 2): the val evaluations with 32 answers that are missing
# to choose its step with the same rule as every other run (runs 6, 7, 9, 10).
# Why: run 2's step 100 was chosen in November with the old rule (val, 8 answers). The seed study compares
#   3 seeds of DAPO 2; all three must have their step chosen the same way: checkpoints 50/100/150/200 on val
#   with 32 answers, most hard targets broken (without broken validators and 469_D). rouget already has
#   step 100's val file (judged there); this script makes steps 50, 150 and 200.
# Where: a free GPU machine that has the env and the SFT model (loriol or linotte), NOT rouget (its /Data is
#   full: each merged model is 4.3 GB). Then on rouget: bash rejudge_dapo.sh 2 <this machine> judges them
#   again and chooses the step over 50/100/150/200. If the step is not 100, test32 must be made for it.
# Steps: copy the LoRA adapters of run 2's checkpoints 50/150/200 from rouget (adapter files only, ~84 MB
#   each, not the optimizer states), merge each into SFT epoch 2, E0 on val with 32 answers. One marker per
#   stage, so a rerun skips finished stages; about 1.5-2 h in all.
#   nohup bash eval_dapo2_seed0.sh > /dev/null 2>&1 &      log: /Data/mohamed.khalil/eval_dapo2_seed0.log
cd ~/Documents/PSC/Graph_expert/build_graph_dataset || exit 1
export VLLM_USE_BREAKABLE_CUDAGRAPH=0
export VLLM_USE_FLASHINFER_SAMPLER=0
export PATH=/Data/mohamed.khalil/envs/hack/bin:/usr/local/bin:/usr/bin:/bin:$PATH
PY=/Data/mohamed.khalil/envs/hack/bin/python
D=/Data/mohamed.khalil
S=$D/eval_dapo2_seed0
LOG=$D/eval_dapo2_seed0.log
R=$D/dapo_run2_seed0          # local copy of run 2's adapters (run 2 itself lives on rouget)
OUT=$D/e0_32
SFT=$D/sft_run1/Qwen3.5-2B-sft1-ep2
G="--eval-dir $D/eval --step1-dir data/step1 --step2-dir $D/step2"
say() { echo "$(date '+%F %T') $(hostname -s) $*" | tee -a $LOG; }
[ "$(hostname -s)" = rouget ] && { echo "not on rouget (its /Data is full); use loriol or linotte"; exit 1; }
[ -d $SFT ] && [ -d $D/eval ] || { echo "missing $SFT or $D/eval on this machine"; exit 1; }
mkdir -p $S $R $OUT
exec 9>$S/lock
flock -n 9 || { echo "already running"; exit 0; }
stage() {
  local name=$1; shift
  [ -f $S/$name.done ] && return 0
  say "START $name"
  if "$@" >> $LOG 2>&1; then touch $S/$name.done; say "DONE $name"; else say "ERROR $name (rerun the script)"; exit 1; fi
}
for C in 50 150 200; do
  A=$R/checkpoint-$C
  stage copy_$C bash -c "mkdir -p '$A' && rsync -a 'rouget:$D/dapo_run2/checkpoint-$C/adapter_config.json' 'rouget:$D/dapo_run2/checkpoint-$C/adapter_model.safetensors' '$A/'"
  M=$R/Qwen3.5-2B-dapo2-s$C
  stage merge_$C bash -c "rm -rf '$M' && $PY merge_lora.py --base '$SFT' --adapter '$A' --out '$M'"
  stage val32_$C $PY run_e0.py --model $M --split val --n-samples 32 --out-dir $OUT $G --gpu-memory-utilization 0.80
done
touch $S/ALL.done
say "ALL DONE: now on rouget: bash rejudge_dapo.sh 2 $(hostname -s)"

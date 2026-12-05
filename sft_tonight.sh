# sft_tonight.sh - 2026-11-24. Waits for Gemma's easy-target generation to finish, then
# builds the SFT data and trains the LoRA adapter (2 epochs, one checkpoint per epoch).
# Start with:  nohup bash sft_tonight.sh > /dev/null 2>&1 &
# If the machine reboots, start the same line again: finished steps are skipped and
# training resumes from its last checkpoint.
cd ~/Documents/PSC/Graph_expert/build_graph_dataset
PY=/Data/mohamed.khalil/envs/hack/bin/python
D=/Data/mohamed.khalil
LOG=$D/sft_tonight.log
say() { echo "== $* $(date)" | tee -a $LOG; }

say "START (waiting for the Gemma easy-target run to finish)"
while pgrep -u "$USER" -f "train_gen_easy" > /dev/null; do sleep 60; done
say "Gemma easy run finished"
grep "targets\]" $D/easy_gen.log | tail -1 >> $LOG

if [ ! -f $D/sft_data/sft_train.jsonl ]; then
  say "1. build SFT data"
  $PY build_sft.py --gen-dirs $D/train_gen,$D/train_gen_easy --eval-dir $D/train_set \
      --out-dir $D/sft_data --max-per-target 2 >> $LOG 2>&1
fi
if [ ! -s $D/sft_data/sft_train.jsonl ]; then say "STOP: no SFT data, see the log"; exit 1; fi

say "2. SFT training (resumes if a checkpoint exists)"
$PY train_sft.py --data $D/sft_data --out-dir $D/sft_run1 --model Qwen/Qwen3.5-2B --epochs 2 >> $LOG 2>&1
say "ALL DONE"

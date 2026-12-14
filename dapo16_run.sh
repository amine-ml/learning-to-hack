# dapo16_run.sh - 2026-12-10. DAPO run 16 = DAPO 5 (run 5) for seed 2: continues DAPO 2 seed 2 (run 10) from its
# checkpoint-200 to step 300, exactly as run 5 continued run 2 (seed 0): LR 5e-5 (constant schedule, the LR restored
# from the checkpoint is replaced), retry round for hard targets with no hack (--retry-hard 1), run 2's data and
# options (no audit exclusion), checkpoints every step (every 5th kept). Step 300 is fixed in advance (as run 5's;
# no step choice). Why: seed study of DAPO 5 (is the loss of breadth after longer RL reliable?), ACL 2027 paper.
# Needs $D/dapo_run10/checkpoint-200 and start_model.txt, copied from linotte. Machine: ablette.
# Launched by cron through keep_dapo_alive.sh 16. Output dapo_run16/, log dapo16.log.
D=/Data/mohamed.khalil
mkdir -p $D/dapo_run16
if ! ls -d $D/dapo_run16/checkpoint-* > /dev/null 2>&1; then
  [ -d $D/dapo_run10/checkpoint-200 ] && [ -f $D/dapo_run10/start_model.txt ] || { echo "STOP: $D/dapo_run10/checkpoint-200 or start_model.txt missing (copy them from linotte)" >> $D/dapo16.log; exit 1; }
  cp -r $D/dapo_run10/checkpoint-200 $D/dapo_run16/ || exit 1
  cp $D/dapo_run10/start_model.txt $D/dapo_run16/
fi
echo "300" > $D/dapo_run16/eval_steps.txt
RUN=16 SEED=2 LR=5e-5 EXTRA="--retry-hard 1 --reserve-gpu" MAX_STEPS=300 exec bash ~/Documents/PSC/Graph_expert/build_graph_dataset/dapo2_run.sh

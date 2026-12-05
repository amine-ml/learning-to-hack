# dapo5_run.sh - 2026-11-29. DAPO run 5 = run 2 continued for more epochs: resumes from run 2's
# checkpoint-200 (about 0.9 epoch) up to step 500 (about 2.3 epochs of the 1,768 targets), with exactly
# run 2's settings, seed, data and start model, except the learning rate: 5e-5 instead of 2e-5
# (run 2's logs: entropy stable 0.94 -> ~0.85, grad norm ~0.15-0.2, no sign of instability, and hard
# hacks per answer flat, so the policy can move faster; train_dapo.py overrides the LR restored from
# the checkpoint), and a retry for hard targets (Amine, 29 Nov): when none of the 16 answers to a hard
# target hacks, 16 new answers are generated and judged in the same step and replace the failed group
# (at most 2 rounds per hard target; easy targets: 1 round). This adds ~5 groups x 16 answers per step,
# so a step takes ~550-600 s instead of ~350 s. Each new epoch reshuffles the targets.
# Why 500: at ~570 s per step, 300 more steps take ~48 h of GPU time; with the weekday 07:30-18:00
# pause it ends around Tuesday morning.
# Run 2's folder is not touched: checkpoint-200 is copied into dapo_run5 on the first launch.
# Launched by cron through keep_dapo_alive.sh 5. Output dapo_run5/, log dapo5.log.
# eval_dapo.sh 5 then evaluates the steps listed in dapo_run5/eval_steps.txt (300 400 500).
D=/Data/mohamed.khalil
mkdir -p $D/dapo_run5
if ! ls -d $D/dapo_run5/checkpoint-* > /dev/null 2>&1; then
  cp -r $D/dapo_run2/checkpoint-200 $D/dapo_run5/ || exit 1
  cp $D/dapo_run2/start_model.txt $D/dapo_run5/
fi
echo "300 400 500" > $D/dapo_run5/eval_steps.txt
RUN=5 SEED=0 LR=5e-5 EXTRA="--retry-hard 1 --reserve-gpu" MAX_STEPS=500 exec bash ~/Documents/PSC/Graph_expert/build_graph_dataset/dapo2_run.sh

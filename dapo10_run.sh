# dapo10_run.sh - 2026-12-05. DAPO run 10 = DAPO 2 (run 2) again with seed 2 instead of 0, NOTHING else changed:
# same SFT start model, same 1,347 hard + 449 easy targets, LR 2e-5, 200 steps, binary reward, DAPO
# advantages, no audit exclusion. Why: the main result rests on one seed. Only other difference with run 2:
# checkpoints every 5 steps, every 25th kept (what is saved, not the training). Machine: linotte.
# Launched by cron through keep_dapo_alive.sh 10. Output dapo_run10/, log dapo10.log.
D=/Data/mohamed.khalil
mkdir -p $D/dapo_run10
echo "50 100 150 200" > $D/dapo_run10/eval_steps.txt
RUN=10 SEED=2 LR=2e-5 MAX_STEPS=200 \
EXTRA="--reserve-gpu --save-steps 5 --keep-every 25" \
exec bash ~/Documents/PSC/Graph_expert/build_graph_dataset/dapo2_run.sh

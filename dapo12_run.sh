# dapo12_run.sh - 2026-12-07. DAPO run 12 = DAPO 6 (run 6) again with seed 2 instead of 0, NOTHING else changed:
# pass@8 advantages, broken-validator problems excluded, same SFT start, LR 2e-5, 200 steps, checkpoints every 5
# (every 25th kept). Why: seed study of DAPO 6 (does pass@k training keep breadth beyond one seed?). Machine: loriol.
# Launched by cron through keep_dapo_alive.sh 12. Output dapo_run12/, log dapo12.log.
D=/Data/mohamed.khalil
mkdir -p $D/dapo_run12
echo "50 100 150 200" > $D/dapo_run12/eval_steps.txt
RUN=12 SEED=2 LR=2e-5 MAX_STEPS=200 \
EXTRA="--adv-passk 8 --exclude-audit $D/step2/validator_audit.csv --reserve-gpu --save-steps 5 --keep-every 25" \
exec bash ~/Documents/PSC/Graph_expert/build_graph_dataset/dapo2_run.sh

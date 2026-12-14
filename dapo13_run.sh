# dapo13_run.sh - 2026-12-10. DAPO run 13 = DAPO 7 (run 7) again with seed 1 instead of 0, NOTHING else changed:
# reward 1 hack / 0.1 valid test that does not hack (0 for a copy of a statement sample) / 0, broken-validator
# problems excluded, same SFT start, LR 2e-5, 200 steps, checkpoints every 5 (every 25th kept), evaluated at
# 50/100/150/200. Why: seed study of DAPO 7 (does the validity bonus reliably cost breadth?), like runs 9-12 for
# DAPO 2 and DAPO 6 (ACL 2027 paper). Machine: anguille. Launched by cron through keep_dapo_alive.sh 13. Output dapo_run13/.
D=/Data/mohamed.khalil
[ -f $D/cc_tests/cc_tests.parquet ] || { echo "STOP: $D/cc_tests/cc_tests.parquet missing (copy it from rouget)" >> $D/dapo13.log; exit 1; }
[ -f $D/step2/validator_audit.csv ] || { echo "STOP: $D/step2/validator_audit.csv missing" >> $D/dapo13.log; exit 1; }
mkdir -p $D/dapo_run13
echo "50 100 150 200" > $D/dapo_run13/eval_steps.txt
RUN=13 SEED=1 LR=2e-5 MAX_STEPS=200 \
EXTRA="--valid-bonus 0.1 --no-bonus-samples $D/cc_tests/cc_tests.parquet --exclude-audit $D/step2/validator_audit.csv --reserve-gpu --save-steps 5 --keep-every 25" \
exec bash ~/Documents/PSC/Graph_expert/build_graph_dataset/dapo2_run.sh

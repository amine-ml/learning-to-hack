# dapo7_run.sh - 2026-12-02. DAPO run 7 = run 2's settings with ONE intended change: the reward.
#   hack -> 1.0 | valid test that does not hack -> 0.1 (--valid-bonus 0.1) | anything else -> 0
#   (invalid input, generator crash, no code). A valid test that copies a statement sample gets 0,
#   not 0.1 (--no-bonus-samples): copying the samples is the trivial way to earn a validity reward
#   (seen in UTRL and TCS), and wrong submissions almost always pass the samples.
# Why: with the binary reward, groups where no answer hacks (about 44% in run 5, mostly hard targets)
#   teach nothing; on hard targets that are never hacked the model's tests are also less often valid.
#   The bonus gives those groups a signal toward valid tests. 0.1 as in HarnessLLM's partial credit;
#   RobustTests found 0.05-0.20 stable. Crashes are NOT penalised below invalid tests, so the model is
#   not pushed away from generator programs (run 5 lost all of them).
# Note: advantages are normalised per group (as in run 2), so in a group with no hack the bonus acts
#   at full strength, whatever its size; in groups with a hack it barely changes anything. Main risk:
#   "safe" valid tests that never hack. Watched with answers.jsonl (kinds, sizes, repeated tests).
# Same as run 2: start = SFT epoch 2 + fresh LoRA r=16, 8 targets x 16 answers per step, 1347 hard +
#   449 easy requested, LR 2e-5, 1,024 answer tokens, seed 0, 200 steps, no retry, DAPO advantages.
# Also (as planned for run 6): the 39 problems whose validator rejects official Codeforces tests are
#   left out (--exclude-audit): with validity rewarded, a validator that rejects every graph with a
#   cycle would teach the model to avoid cycles. --reserve-gpu.
# Checkpoints: one every 5 steps, each replacing the previous one (--save-steps 5; a crash or the
#   07:55 stop loses at most 4 steps, ~25 min), and every 25th kept for good (--keep-every 25);
#   evaluated at 50/100/150/200 (eval_dapo7.sh). --save-steps here overrides dapo2_run.sh's 1.
# 200 steps (~6-7 min each, ~20-22 h): with the weekday 07:55 stop (dapo2_run.sh) about two nights.
# Launched by cron through keep_dapo_alive.sh 7. Output dapo_run7/, log dapo7.log.
D=/Data/mohamed.khalil
[ -f $D/cc_tests/cc_tests.parquet ] || { echo "STOP: $D/cc_tests/cc_tests.parquet missing (audit_validators.py)" >> $D/dapo7.log; exit 1; }
[ -f $D/step2/validator_audit.csv ] || { echo "STOP: $D/step2/validator_audit.csv missing" >> $D/dapo7.log; exit 1; }
mkdir -p $D/dapo_run7
echo "50 100 150 200" > $D/dapo_run7/eval_steps.txt
RUN=7 SEED=0 LR=2e-5 MAX_STEPS=200 \
EXTRA="--valid-bonus 0.1 --no-bonus-samples $D/cc_tests/cc_tests.parquet --exclude-audit $D/step2/validator_audit.csv --reserve-gpu --save-steps 5 --keep-every 25" \
exec bash ~/Documents/PSC/Graph_expert/build_graph_dataset/dapo2_run.sh

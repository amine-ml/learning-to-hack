# dapo6_run.sh - 2026-11-30. DAPO run 6 = run 2's settings with ONE change: pass@8 advantages
# (train_dapo.py --adv-passk 8, Chen et al. 2025) instead of DAPO's pass@1 advantages.
# Why: run 5 (longer, stronger DAPO) raised the hack rate per answer but broke significantly fewer
# distinct targets with 32 answers (val and test). Pass@8 gives (almost) no weight to targets the
# model already hacks often (0 from 9 hacks out of 16) and most weight to targets hacked rarely, so
# training should widen what the model reaches instead of sharpening what it already does.
# Same as run 2: start = SFT epoch 2 + fresh LoRA r=16, 8 targets x 16 answers per step, 1347 hard +
# 449 easy requested, LR 2e-5 (pass@8 advantages are rescaled to DAPO's mean |A|, so 2e-5 means the
# same step size), 1,024 answer tokens, binary reward, seed 0. No hard-target retry (run 2 had none).
# Also: the 39 problems whose validator rejects official Codeforces tests are left out of the pool
# (--exclude-audit; about 75 hard + 216 easy train targets), --reserve-gpu.
# Checkpoints (2026-12-02, as run 7): one every 5 steps, each replacing the previous one (--save-steps 5,
# overrides dapo2_run.sh's 1), every 25th kept for good; 50/100/150/200 evaluated on val with 32
# answers (eval_dapo6.sh, on rouget). Trained on traquet in parallel with run 7 on rouget: the
# training reward may be judged on another machine; every compared number is judged on rouget.
# 200 steps (~350 s each, ~20 h): with the weekday 07:55 stop (dapo2_run.sh) about two nights.
# Launched by cron through keep_dapo_alive.sh 6. Output dapo_run6/, log dapo6.log.
D=/Data/mohamed.khalil
mkdir -p $D/dapo_run6
echo "50 100 150 200" > $D/dapo_run6/eval_steps.txt
RUN=6 SEED=0 LR=2e-5 MAX_STEPS=200 \
EXTRA="--adv-passk 8 --exclude-audit $D/step2/validator_audit.csv --reserve-gpu --save-steps 5 --keep-every 25" \
exec bash ~/Documents/PSC/Graph_expert/build_graph_dataset/dapo2_run.sh

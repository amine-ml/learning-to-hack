# dapo8_run.sh - 2026-12-04. DAPO run 8 = run 2's settings + RepExp exploration bonus (ONE intended change
# from run 2, besides the audit exclusion that runs 6 and 7 also have).
#   reward = hack (1/0, binary as in run 2) + BETA x bonus; bonus = leverage of the answer's representation
#   inside its group of 16 (Tuyls et al. 2025, arXiv:2510.11686; verl-recipe rep_exp, its
#   train_elliptical.sh settings): representation = mean over the answer's tokens of the frozen SFT
#   model's last hidden state (our policy with the LoRA adapter switched off), sparse random projection
#   to DIM dimensions (new projection each step), ridge lambda 0.01, bonus in [0, 1).
#   The bonus is OFF in groups where no answer hacks (recipe: turn_off_elliptical_if_none_correct=True):
#   it never creates a signal by itself, so it cannot reward "safe" tests the way run 7's bonus did; it only
#   reorders answers inside groups that already have a hack (novel answers get a higher reward).
# Why: DAPO 5 lost breadth (pass@32 fell); the paper reports RepExp keeps pass@k at large k where GRPO
#   collapses (AIME 2024: pass@80 = GRPO's pass@256). Our primary measure is pass@8 on hard test targets.
# BETA 0.01 and lambda 0.01 as the paper/recipe. DIM: the recipe's 32 unless measure_repexp.py (run on
#   rouget before launch) shows the bonus does not separate our answers at 32 (rule in that script).
# Same as run 2/6/7: SFT epoch 2 + fresh LoRA r=16, 8 targets x 16 answers per step, 1347 hard + 449 easy
#   requested, LR 2e-5, 1,024 answer tokens, seed 0, 200 steps, DAPO advantages (recomputed from the new
#   rewards with TRL's own formula; a step where they cannot be matched falls back to plain DAPO and says
#   so in dapo8.log), --exclude-audit, --reserve-gpu. Checkpoints every 5 steps (rolling), every 25 kept.
# Extra cost: one forward pass of the SFT model per answer in groups with a hack (~2-3 groups per step);
#   measured by measure_repexp.py. Per-step bonus details in dapo_run8/repexp_log.jsonl.
# Launched by cron through keep_dapo_alive.sh 8. Output dapo_run8/, log dapo8.log.
BETA=0.01
DIM=32
D=/Data/mohamed.khalil
[ -f $D/step2/validator_audit.csv ] || { echo "STOP: $D/step2/validator_audit.csv missing" >> $D/dapo8.log; exit 1; }
mkdir -p $D/dapo_run8
echo "50 100 150 200" > $D/dapo_run8/eval_steps.txt
RUN=8 SEED=0 LR=2e-5 MAX_STEPS=200 \
EXTRA="--repexp-beta $BETA --repexp-dim $DIM --repexp-lamb 0.01 --exclude-audit $D/step2/validator_audit.csv --reserve-gpu --save-steps 5 --keep-every 25" \
exec bash ~/Documents/PSC/Graph_expert/build_graph_dataset/dapo2_run.sh

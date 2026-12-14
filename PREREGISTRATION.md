<!-- Copy of the pre-registration kept during the project (originally preregistration_test_v2.md). Each part is dated
with the time it was fixed; RESULT lines and the last section were added after the data existed, as marked.
The StillWrong transfer evaluation (README, "In progress") has no pre-registered test. -->

# Test set v2 and pooled primary test (fixed 2026-12-09 21:40, before any answer is generated on v2)

Decided by Amine. Also recorded in the project log ("Learning to Hack: Project Log").
Amended 21:45 (still before any answer on v2): cap of hard targets per problem in v2 raised from 5 to 20.
RESULT (2026-12-10 08:24): primary SIGNIFICANT, DAPO 6 mean - SFT, hard pass@8 pooled: +1.56, 97% [+0.41, +2.72].
Addendum 2026-12-10 22:52 (DAPO 7 seed study, fixed before any result of its seeds 1 and 2): see the end.
Addendum 2026-12-10 23:02 (DAPO 5 seed study, fixed before its seeds 1 and 2 started): see the end.
RESULT A (2026-12-12 13:00, pooled_seeds.py md5 c4bbf26f): DAPO 7 primary SIGNIFICANT, DAPO 7 mean - DAPO 2 mean,
  easy pass@8 pooled: -5.52, 97% [-8.89, -2.16] (hypothesis confirmed).
RESULT B (same run): DAPO 5 primary NOT significant, DAPO 5 mean - DAPO 2 mean, hard pass@32 pooled: -0.12,
  97% [-2.07, +1.84] (seed 0's loss of breadth did not replicate).

## Why
On the first test set, intervals are limited by the number of hard problems (89 of 145).
DAPO 6 mean of 3 seeds - SFT, hard pass@8: +1.7 [-0.2, +3.6] (not significant).
A second, disjoint set of targets on the same test problems narrows the intervals.

## Why cap 20 (variance_parts.py on the first set, 21:43)
Intra-problem correlation of the primary per-target difference: 0.09; 86% of the variance is within problems,
so more targets per problem narrow the interval. The model reproduces the first set's real half-width (1.94 vs 1.9).
Predicted 95% half-width of the pooled primary with about 115 problems:
cap 5 +/-1.29, cap 10 +/-1.12, cap 20 about +/-1.02 (the cap-20 figure assumes about 4x today's targets per
problem; it depends on how many problems have more than 10 hard targets).
Cost: more GPU time for the v2 generation (32 answers x 8 models per target).
Note for the paper: target-rich problems weigh more in the pooled score (up to 25 targets vs 1).

## Targets (test set v2)
- The 145 kept test problems.
- Up to 100 wrong C++ submissions per problem (all if fewer), none of those labelled in step2/labels.parquet.
  label_targets.py --exclude-labels /Data/$USER/step2/labels.parquet --wrong-seed 1 --n-wrong 100 --splits test
  (patched label_targets.py md5 3bc4d0907e2a6232f6c098c105ce683d; reference solutions and tests unchanged).
  Labelled on loriol into /Data/$USER/step2_v2 (label_v2.sh).
- Built with build_eval_set.py, same rules as the first set except the cap: hard = passes_all with
  max_time_ratio < 0.5; at most 20 hard + 1 easy per problem; seed 0; same excluded problems.
  The first set keeps its cap of 5.
- A new target whose code is identical (after stripping whitespace) to a target of the first set is dropped.

## Models (no new choice of step)
- SFT epoch 2
- DAPO 2 seeds 0/1/2 at steps 100/100/150 (runs 2, 9, 10)
- DAPO 6 seeds 0/1/2 at steps 150/150/200 (runs 6, 11, 12)
- Base Qwen3.5-2B (descriptive baseline)
32 answers per target, prompt v4, same sampling as before, all judged on rouget.

## PRIMARY
Test, hard targets, pass@8 (unbiased estimator from 32 answers).
DAPO 6 mean of its 3 seeds (per target) - SFT.
First and second sets POOLED: each problem keeps all its targets of both sets.
Paired bootstrap over problems, 10,000 draws.
Significant only if the two-sided 97% interval excludes 0
(stricter level for this second look at a question already examined on the first set).

## Secondary (all reported, whatever they show)
- Same comparison on the second set alone
- DAPO 2 mean - SFT, pooled
- DAPO 6 mean - DAPO 2 mean, pass@8 and pass@32
- Every k; easy targets; without the problems with broken validators

## Rule
Nothing here (models, steps, targets, measure, level) changes after the first answer on v2 is generated.
A model that fails to generate is reported, not replaced.

## Addendum 2026-12-10 22:52: DAPO 7 seed study (fixed before any result of DAPO 7 seeds 1 and 2)
Decided by Amine. Run 13 (DAPO 7, seed 1) had just started on anguille; run 14 (seed 2) not started.
- Runs: 13 = run 7 with SEED=1, 14 = run 7 with SEED=2, nothing else changed (dapo13_run.sh, dapo14_run.sh).
- Step of each seed: chosen on val by the usual rule (most hard targets broken by at least one of 32 answers,
  without broken validators and 469_D; ties: hack rate, then earlier step), judged on rouget.
  DAPO 7 seed 0 keeps its step 50.
- Each seed evaluated with 32 answers on the first test set and on test set v2; all judged on rouget.
- DAPO 7 PRIMARY: test, EASY targets, pass@8, DAPO 7 mean of its 3 seeds - DAPO 2 mean of its 3 seeds
  (per target), first and second sets pooled, paired bootstrap over problems (10,000 draws), significant only if
  the two-sided 97% interval excludes 0 (second look: seed 0 was already seen, -6.7 vs DAPO 2 seed 0).
  Hypothesis: the validity bonus is gamed (safe valid tests) and costs breadth, i.e. a negative difference.
- Secondary (reported whatever they show): hard targets; every k; second set alone; DAPO 7 mean - SFT;
  without broken validators.

## Addendum 2026-12-10 23:02: DAPO 5 seed study (fixed before its seeds 1 and 2 started)
Decided by Amine.
- Runs: 15 = DAPO 5 for seed 1: continues DAPO 2 seed 1 (run 9) from its checkpoint-200 to step 300;
  16 = the same for seed 2 from run 10's checkpoint-200. Exactly as run 5 continued run 2 (seed 0): LR 5e-5
  (constant schedule), --retry-hard 1, run 2's data and options (no audit exclusion), a checkpoint every step
  (dapo15_run.sh, dapo16_run.sh). Machines: carrelet and ablette.
- Step 300 fixed in advance for every seed (run 5 was evaluated only at 300; no step choice).
- Each seed evaluated with 32 answers on the first test set and on test set v2 (DAPO 5 seed 0 too on v2);
  all judged on rouget.
- DAPO 5 PRIMARY: test, HARD targets, pass@32, DAPO 5 mean of its 3 seeds - DAPO 2 mean of its 3 seeds
  (per target), first and second sets pooled, paired bootstrap over problems (10,000 draws), significant only if
  the two-sided 97% interval excludes 0 (second look: seed 0 already seen, 18.8 vs 25.8).
  Hypothesis: longer RL at a higher learning rate loses breadth, i.e. a negative difference.
- Secondary (reported whatever they show): pass@1 (expected positive); every k; easy targets; second set alone;
  DAPO 5 mean - SFT; without broken validators.
- Limit: DAPO 5 changes three things at once (more steps, LR, retry); seeds test whether the loss is reliable,
  not which change causes it.

## Results of the two seed studies (2026-12-12 13:00; full output /Data/$USER/stats/pooled_seeds.txt on rouget)
Steps used: DAPO 7 seeds 0/1/2 at 50/100/50 (seeds 1 and 2 chosen on val; the choice was re-made on rouget-judged
val files and CONFIRMED for both, see rejudge_seeds.sh); DAPO 5 seeds 0/1/2 at 300.
Process note: eval_seeds.sh first chose the step on the training machine's verdicts, while the addendum asks for
rouget. Fixed on 2026-12-12 ~01:30 (before any val file of runs 13/14 existed) by re-judging every val file on rouget
and applying the rule there; both choices matched. Verdict agreement rouget vs training machine on the 17 files
re-judged on Dec 11-12: 0 to 7 changed verdicts per file (at most 0.02%), none on the 8 val files. Part of the
re-judging ran while another user's training job loaded rouget's CPU (load ~18 on 16 cores); agreement was the same
as for a file re-judged on Dec 10 without that load.
Reproduction check in the same script: DAPO 6 - SFT, hard pass@8 pooled = +1.56 [95% +0.52, +2.63] (as the primary).

PRIMARY A, DAPO 7 - DAPO 2, easy, pooled (289 targets / 145 problems):
  k=1 +0.56  k=2 -1.20  k=4 -3.38  k=8 -5.52 [95% -8.60, -2.52; 97% -8.89, -2.16]  k=16 -7.35  k=32 -9.11
  Secondary: hard pass@32 -2.40 [-4.41, -0.37] (hard pass@8 -0.36); easy, second set alone, pass@8 -4.43
  [-8.94, +0.01]; without broken validators pass@8 -5.77; DAPO 7 - SFT easy pass@8 -1.91, pass@32 -6.34
  [-11.49, -1.26].
PRIMARY B, DAPO 5 - DAPO 2, hard, pooled (1,653 targets / 120 problems):
  k=1 +0.74 [+0.24, +1.38]  k=2 +0.96  k=4 +1.06  k=8 +0.94  k=16 +0.58  k=32 -0.12 [97% -2.07, +1.84]
  Secondary: easy pass@1 +1.60 [+0.68, +2.52], easy pass@32 -3.81 [-6.55, -1.15]; second set alone hard pass@32
  -0.17; DAPO 5 - SFT hard pass@8 +2.14 [+0.48, +4.07].
Pooled pass@k (%), hard, mean of 3 seeds, k=1/8/32: SFT 2.1/10.0/20.9; DAPO 2 2.4/11.2/22.7; DAPO 6 2.4/11.6/24.5;
  DAPO 7 2.5/10.8/20.3; DAPO 5 3.1/12.2/22.6.  Easy: SFT 15.9/39.3/57.4; DAPO 2 17.8/42.9/60.2;
  DAPO 6 17.4/44.9/63.6; DAPO 7 18.4/37.3/51.1; DAPO 5 19.4/42.6/56.4.
Base model (second set only, descriptive), hard k=1/8/32: 0.8/5.2/13.6 (SFT on that set 2.2/9.9/20.6);
  easy 6.7/29.1/50.0.

"""How much would more targets per problem tighten the interval? (CPU, about a minute). 2026-12-09.

Quantity: the primary measure, per target d = (mean over the method's seeds of pass@8) - (SFT's pass@8), on test
hard_fast targets of the FIRST test set (32 answers, judged on rouget). The interval of the mean of d comes from a
bootstrap over problems, so its standard error behaves like
    SE^2 ~ (s2_between + s2_within / m) / P
(P problems, m targets per problem). Two ways to measure the two parts:
  1. one-way random-effects ANOVA (method of moments, unbalanced) on d;
  2. empirical: keep at most m = 1..5 targets per problem (random subsets, 20 repeats), compute the bootstrap SE each
     time, and fit SE^2 = a + b / m_eff (m_eff = mean targets per problem kept).
Then predicts the bootstrap SE for: the first set as is; pooled first + second set (about twice the targets per
problem) with a cap of 5 in the second set; the same with a cap of 10 (about three times); and the effect of more
problems (P x 115/89, the expected growth). Predictions assume new targets behave like the current ones.
  python variance_parts.py            (defaults: DAPO 6 seeds 150/150/200 vs SFT)
"""
import argparse
import numpy as np
from passk_stats import load, passk

D = "/Data/mohamed.khalil"
ap = argparse.ArgumentParser()
ap.add_argument("--dir", default=f"{D}/e0_32")
ap.add_argument("--ref", default="Qwen3.5-2B-sft1-ep2")
ap.add_argument("--seeds", default="Qwen3.5-2B-dapo6-s150,Qwen3.5-2B-dapo11-s150,Qwen3.5-2B-dapo12-s200")
ap.add_argument("--k", type=int, default=8)
ap.add_argument("--draws", type=int, default=2000)
ap.add_argument("--repeats", type=int, default=20)
args = ap.parse_args()
rng = np.random.default_rng(0)

f = lambda s: f"{args.dir}/{s}_test_nothink_s0_p4.jsonl"
R = load(f(args.ref)); S = [load(f(s)) for s in args.seeds.split(",")]
d = {}
for t, (cat, pid, n, c) in R.items():
    if cat != "hard_fast" or not all(t in s for s in S):
        continue
    vs = [passk(s[t][2], s[t][3], args.k) for s in S]; vr = passk(n, c, args.k)
    if vr is None or None in vs:
        continue
    d.setdefault(pid, []).append(sum(vs) / len(vs) - vr)
probs = sorted(d); P = len(probs); N = sum(len(v) for v in d.values())
allv = np.concatenate([d[p] for p in probs])
print(f"{N} targets on {P} problems; mean d = {100*allv.mean():+.2f} points (pass@{args.k})")
print("targets per problem:", {m: sum(len(d[p]) == m for p in probs) for m in range(1, 6)})

# 1. ANOVA (method of moments)
ni = np.array([len(d[p]) for p in probs]); means = np.array([np.mean(d[p]) for p in probs])
ssw = sum(((np.array(d[p]) - np.mean(d[p])) ** 2).sum() for p in probs)
msw = ssw / (N - P)
ssb = (ni * (means - allv.mean()) ** 2).sum(); msb = ssb / (P - 1)
n0 = (N - (ni ** 2).sum() / N) / (P - 1)
s2b = max(0.0, (msb - msw) / n0)
print(f"\n1. ANOVA: s2_within = {1e4*msw:.2f}, s2_between = {1e4*s2b:.2f} (points^2); "
      f"intra-problem correlation = {s2b / (s2b + msw):.2f}")


def boot_se(groups):
    """bootstrap over problems of the target-weighted mean, as in seed_stats.py"""
    sums = np.array([g.sum() for g in groups]); cnt = np.array([len(g) for g in groups])
    W = rng.multinomial(len(groups), [1 / len(groups)] * len(groups), size=args.draws)
    return ((W @ sums) / (W @ cnt)).std()


# 2. empirical: subsample at most m targets per problem
rows = []
for m in range(1, 6):
    ses, meff = [], []
    for _ in range(args.repeats):
        g = [rng.permutation(np.array(d[p]))[:m] for p in probs]
        ses.append(boot_se(g)); meff.append(np.mean([len(x) for x in g]))
    rows.append((m, np.mean(meff), np.mean(ses)))
    print(f"   cap {m}: {np.mean(meff):.2f} targets/problem, bootstrap SE {100*np.mean(ses):.3f} points")
X = np.array([[1, 1 / r[1]] for r in rows]); y = np.array([r[2] ** 2 for r in rows])
a, b = np.linalg.lstsq(X, y, rcond=None)[0]
print(f"2. fit SE^2 = a + b/m: a (between part) = {1e4*a:.3f}, b/m at today's m (within part) = "
      f"{1e4*b/rows[-1][1]:.3f} points^2 -> {100*max(a,0)/(max(a,0)+b/rows[-1][1]):.0f}% of the variance is between problems")

m0 = rows[-1][1]
def pred(mult, pfac=1.0):
    return 1.96 * np.sqrt(max(a, 0) + b / (m0 * mult)) / np.sqrt(pfac)
print(f"\nPredicted half-width of the 95% interval (points), same {P} problems:")
print(f"   first set as is ({m0:.1f} targets/problem):           +/- {100*pred(1):.2f}")
print(f"   pooled, cap 5 in the new set (~2x targets):        +/- {100*pred(2):.2f}")
print(f"   pooled, cap 10 in the new set (~3x targets):       +/- {100*pred(3):.2f}")
print(f"   infinitely many targets per problem:               +/- {100*1.96*np.sqrt(max(a,0)):.2f}")
print(f"With {round(P*115/89)} problems instead of {P} (expected growth):")
print(f"   pooled, cap 5: +/- {100*pred(2, 115/89):.2f}    pooled, cap 10: +/- {100*pred(3, 115/89):.2f}")
print("(97% interval: multiply by 1.09)")

"""DAPO 6 vs DAPO 2, each as the mean of its 3 seeds (CPU, a minute). 2026-12-09.
For every target: pass@k of each seed (unbiased estimator, 32 answers), mean over a method's seeds,
difference B - A; paired bootstrap over problems (10,000 draws). Exploratory: not a test fixed in advance.
  python compare_methods.py   (defaults: A = DAPO 2 steps 100/100/150, B = DAPO 6 steps 150/150/200)
"""
import argparse, csv, os
import numpy as np
from passk_stats import boot_weights, load, passk

D = "/Data/mohamed.khalil"
ap = argparse.ArgumentParser()
ap.add_argument("--dir", default=f"{D}/e0_32")
ap.add_argument("--a", default="DAPO2=Qwen3.5-2B-dapo2-s100,Qwen3.5-2B-dapo9-s100,Qwen3.5-2B-dapo10-s150")
ap.add_argument("--b", default="DAPO6=Qwen3.5-2B-dapo6-s150,Qwen3.5-2B-dapo11-s150,Qwen3.5-2B-dapo12-s200")
ap.add_argument("--audit", default=f"{D}/step2/validator_audit.csv")
ap.add_argument("--ks", default="1,2,4,8,16,32")
ap.add_argument("--draws", type=int, default=10000)
args = ap.parse_args()
(na, sa), (nb, sb) = [x.split("=", 1) for x in (args.a, args.b)]
sa, sb = sa.split(","), sb.split(",")
excl = {"469_D"}
if os.path.exists(args.audit):
    excl |= {r["id"] for r in csv.DictReader(open(args.audit)) if r["status"] == "rejects_official"}
rng = np.random.default_rng(0)
for split in ("test", "val"):
    A = [load(f"{args.dir}/{s}_{split}_nothink_s0_p4.jsonl") for s in sa]
    B = [load(f"{args.dir}/{s}_{split}_nothink_s0_p4.jsonl") for s in sb]
    for cat in ("hard_fast", "easy"):
        for ver in ("all", "without"):
            keys = [t for t, v in A[0].items() if v[0] == cat and (ver == "all" or v[1] not in excl)
                    and all(t in m for m in A + B)]
            probs = sorted({A[0][t][1] for t in keys}); pi = {p: i for i, p in enumerate(probs)}
            W = boot_weights(len(probs), args.draws, rng)
            print(f"\n--- {split} {cat} [{ver}]: {len(keys)} targets / {len(probs)} problems   "
                  f"{nb} mean - {na} mean [95% CI]  P(<=0)")
            for k in map(int, args.ks.split(",")):
                SA, SB, NN = (np.zeros(len(probs)) for _ in range(3))
                for t in keys:
                    va = [passk(m[t][2], m[t][3], k) for m in A]
                    vb = [passk(m[t][2], m[t][3], k) for m in B]
                    if None in va or None in vb:
                        continue
                    i = pi[A[0][t][1]]
                    SA[i] += sum(va) / len(va); SB[i] += sum(vb) / len(vb); NN[i] += 1
                bd = (W @ SB - W @ SA) / (W @ NN)
                lo, hi = np.percentile(bd, [2.5, 97.5])
                d = (SB.sum() - SA.sum()) / NN.sum()
                mark = " *" if lo > 0 or hi < 0 else ""
                print(f"  k={k:<3} {na} {100*SA.sum()/NN.sum():5.1f}  {nb} {100*SB.sum()/NN.sum():5.1f}   "
                      f"{100*d:+5.1f} [{100*lo:+5.1f}, {100*hi:+5.1f}]{mark:2} {(bd <= 0).mean():.3f}")
print("\n* = 95% interval excludes 0. Exploratory comparison (not fixed in advance).")

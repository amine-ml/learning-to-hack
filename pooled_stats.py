"""Pre-registered analysis of test set v2 (preregistration_test_v2.md, fixed 2026-12-09 21:40, cap amended 21:45).

PRIMARY: test, hard_fast, pass@8, DAPO 6 mean of its 3 seeds (per target) - SFT, first and second test sets POOLED
(each problem keeps all its targets of both sets; the sets share no submission), paired bootstrap over problems
(10,000 draws, seed 0), significant only if the two-sided 97% interval excludes 0.
Secondary (all printed): the same on the second set alone and on the first set alone; DAPO 2 mean - SFT;
DAPO 6 mean - DAPO 2 mean; k = 1, 2, 4, 8, 16, 32; easy targets; without the problems with broken validators.
All files must have been judged on rouget (run it on rouget). CPU, about a minute.
  python pooled_stats.py > /Data/mohamed.khalil/stats/pooled_v1_v2.txt
"""
import argparse, csv, os
import numpy as np
from passk_stats import boot_weights, load, passk

D = "/Data/mohamed.khalil"
ap = argparse.ArgumentParser()
ap.add_argument("--dir1", default=f"{D}/e0_32", help="first test set (32 answers)")
ap.add_argument("--dir2", default=f"{D}/e0_32_v2", help="second test set (32 answers)")
ap.add_argument("--sft", default="Qwen3.5-2B-sft1-ep2")
ap.add_argument("--dapo6", default="Qwen3.5-2B-dapo6-s150,Qwen3.5-2B-dapo11-s150,Qwen3.5-2B-dapo12-s200")
ap.add_argument("--dapo2", default="Qwen3.5-2B-dapo2-s100,Qwen3.5-2B-dapo9-s100,Qwen3.5-2B-dapo10-s150")
ap.add_argument("--audit", default=f"{D}/step2/validator_audit.csv")
ap.add_argument("--draws", type=int, default=10000)
args = ap.parse_args()
KS = (1, 2, 4, 8, 16, 32)
excl = {"469_D"}
if os.path.exists(args.audit):
    excl |= {r["id"] for r in csv.DictReader(open(args.audit)) if r["status"] == "rejects_official"}


def files(d, stem):
    return load(f"{d}/{stem}_test_nothink_s0_p4.jsonl")


def model(stem):
    """targets of both sets, tagged with their set; target ids cannot collide (disjoint submissions)"""
    out = {}
    for tag, d in (("1", args.dir1), ("2", args.dir2)):
        for t, v in files(d, stem).items():
            out[(tag, t)] = v
    return out


M = {"SFT": model(args.sft),
     "DAPO6": [model(s) for s in args.dapo6.split(",")],
     "DAPO2": [model(s) for s in args.dapo2.split(",")]}
print("files: SFT", args.sft, "| DAPO6", args.dapo6, "| DAPO2", args.dapo2)


def mean_pk(models, key, k):
    v = [passk(m[key][2], m[key][3], k) for m in models]
    return None if None in v else sum(v) / len(v)


def compare(b_name, a_name, cat, sets, ver, rng):
    B = M[b_name] if isinstance(M[b_name], list) else [M[b_name]]
    A = M[a_name] if isinstance(M[a_name], list) else [M[a_name]]
    keys = [key for key, v in A[0].items() if key[0] in sets and v[0] == cat
            and (ver == "all" or v[1] not in excl) and all(key in m for m in A + B)]
    probs = sorted({A[0][key][1] for key in keys}); pi = {p: i for i, p in enumerate(probs)}
    if not probs:
        print(f"\n--- {b_name} mean - {a_name} mean | test {cat} [{ver}] | set(s) {'+'.join(sets)}: no targets"); return
    W = boot_weights(len(probs), args.draws, rng)
    print(f"\n--- {b_name} mean - {a_name} mean | test {cat} [{ver}] | set(s) {'+'.join(sets)}: "
          f"{len(keys)} targets / {len(probs)} problems")
    print(f"  {'k':>3}  {a_name:>6}  {b_name:>6}    diff   [95% CI]          [97% CI]          P(<=0)")
    for k in KS:
        SA, SB, NN = (np.zeros(len(probs)) for _ in range(3))
        for key in keys:
            va, vb = mean_pk(A, key, k), mean_pk(B, key, k)
            if va is None or vb is None:
                continue
            i = pi[A[0][key][1]]
            SA[i] += va; SB[i] += vb; NN[i] += 1
        bd = (W @ SB - W @ SA) / (W @ NN)
        l95, h95, l97, h97 = np.percentile(bd, [2.5, 97.5, 1.5, 98.5])
        d = (SB.sum() - SA.sum()) / NN.sum()
        prim = (b_name, a_name, cat, sets, ver, k) == ("DAPO6", "SFT", "hard_fast", ("1", "2"), "all", 8)
        sig = ("  SIGNIFICANT (97% excludes 0)" if (l97 > 0 or h97 < 0) else "  not significant (97% includes 0)") if prim else ""
        print(f"  {k:>3}  {100*SA.sum()/NN.sum():6.1f}  {100*SB.sum()/NN.sum():6.1f}   {100*d:+5.2f}  "
              f"[{100*l95:+5.2f}, {100*h95:+5.2f}]  [{100*l97:+5.2f}, {100*h97:+5.2f}]  {(bd <= 0).mean():.4f}"
              + ("   <== PRIMARY" + sig if prim else ""))


rng = np.random.default_rng(0)
print("\n==================== PRIMARY (pre-registered) ====================")
compare("DAPO6", "SFT", "hard_fast", ("1", "2"), "all", rng)
print("\n==================== SECONDARY ====================")
for sets in (("2",), ("1",)):
    compare("DAPO6", "SFT", "hard_fast", sets, "all", rng)
compare("DAPO2", "SFT", "hard_fast", ("1", "2"), "all", rng)
compare("DAPO6", "DAPO2", "hard_fast", ("1", "2"), "all", rng)
compare("DAPO2", "SFT", "hard_fast", ("2",), "all", rng)
compare("DAPO6", "DAPO2", "hard_fast", ("2",), "all", rng)
for b, a in (("DAPO6", "SFT"), ("DAPO2", "SFT"), ("DAPO6", "DAPO2")):
    compare(b, a, "hard_fast", ("1", "2"), "without", rng)
    compare(b, a, "easy", ("1", "2"), "all", rng)
print("\nPrimary rule: significant only if the two-sided 97% interval excludes 0. Everything else is secondary.")

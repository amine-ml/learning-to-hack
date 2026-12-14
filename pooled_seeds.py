"""pooled_seeds.py - 2026-12-12. Pre-registered analysis of the two seed studies fixed on 2026-12-10
(preregistration_test_v2.md, addenda 22:52 and 23:02), in the same frame as pooled_stats.py.

PRIMARY A (DAPO 7, addendum 22:52): test, EASY targets, pass@8, DAPO 7 mean of its 3 seeds - DAPO 2 mean of its 3 seeds
  (per target), first and second test sets POOLED, paired bootstrap over problems (10,000 draws, seed 0), significant
  only if the two-sided 97% interval excludes 0. Hypothesis: negative (the validity bonus is gamed).
PRIMARY B (DAPO 5, addendum 23:02): test, HARD targets, pass@32, DAPO 5 mean - DAPO 2 mean, same frame.
  Hypothesis: negative (longer RL at a higher learning rate loses breadth).
Secondary (all printed, whatever they show): every k; the other category (hard for DAPO 7, easy for DAPO 5); second set
  alone; each vs SFT; without the problems with broken validators; plus the pooled pass@k table of every model and the
  base model on the second set (the only set where it has 32 answers; descriptive).
Steps (fixed or chosen on val as pre-registered, step choice of runs 13/14 confirmed on rouget 2026-12-12):
  DAPO 7 = runs 7 / 13 / 14 at steps 50 / 100 / 50;  DAPO 5 = runs 5 / 15 / 16 at step 300.
All files must have been judged on rouget (run it on rouget). CPU, about two minutes.
  python pooled_seeds.py > /Data/mohamed.khalil/stats/pooled_seeds.txt
A missing file stops the script with its name; a target without exactly 32 answers is reported (WARNING) and, as in
pooled_stats.py, drops out of pass@k for k above its number of answers.
"""
import argparse, csv, os, sys
import numpy as np
from passk_stats import boot_weights, load, passk

D = "/Data/mohamed.khalil"
ap = argparse.ArgumentParser()
ap.add_argument("--dir1", default=f"{D}/e0_32", help="first test set (32 answers)")
ap.add_argument("--dir2", default=f"{D}/e0_32_v2", help="second test set (32 answers)")
ap.add_argument("--sft", default="Qwen3.5-2B-sft1-ep2")
ap.add_argument("--dapo2", default="Qwen3.5-2B-dapo2-s100,Qwen3.5-2B-dapo9-s100,Qwen3.5-2B-dapo10-s150")
ap.add_argument("--dapo6", default="Qwen3.5-2B-dapo6-s150,Qwen3.5-2B-dapo11-s150,Qwen3.5-2B-dapo12-s200")
ap.add_argument("--dapo7", default="Qwen3.5-2B-dapo7-s50,Qwen3.5-2B-dapo13-s100,Qwen3.5-2B-dapo14-s50")
ap.add_argument("--dapo5", default="Qwen3.5-2B-dapo5-s300,Qwen3.5-2B-dapo15-s300,Qwen3.5-2B-dapo16-s300")
ap.add_argument("--base", default="Qwen3.5-2B", help="base model, second set only (descriptive)")
ap.add_argument("--audit", default=f"{D}/step2/validator_audit.csv")
ap.add_argument("--draws", type=int, default=10000)
ap.add_argument("--n-answers", type=int, default=32)
args = ap.parse_args()
KS = (1, 2, 4, 8, 16, 32)
excl = {"469_D"}
if os.path.exists(args.audit):
    excl |= {r["id"] for r in csv.DictReader(open(args.audit)) if r["status"] == "rejects_official"}


def path(d, stem):
    return f"{d}/{stem}_test_nothink_s0_p4.jsonl"


def model(stem, sets=(("1", "dir1"), ("2", "dir2"))):
    """targets of the given sets, tagged with their set (target ids cannot collide: disjoint submissions)"""
    out = {}
    for tag, attr in sets:
        p = path(getattr(args, attr), stem)
        if not os.path.exists(p):
            sys.exit(f"STOP: missing file {p}")
        T = load(p)
        short = [t for t, v in T.items() if v[2] != args.n_answers]
        if short:   # as in pooled_stats.py, such targets drop out of pass@k for k above their count; said, not hidden
            print(f"WARNING: {p}: {len(short)} targets without exactly {args.n_answers} answers")
        for t, v in T.items():
            out[(tag, t)] = v
    return out


M = {"SFT": [model(args.sft)]}
for name in ("DAPO2", "DAPO6", "DAPO7", "DAPO5"):
    M[name] = [model(s) for s in getattr(args, name.lower()).split(",")]
for name in M:
    sizes = {len(m) for m in M[name]}
    if len(sizes) != 1:
        sys.exit(f"STOP: the files of {name} do not have the same targets ({sizes})")
print("files:", {k: getattr(args, k.lower()) if k != "SFT" else args.sft for k in M})
print(f"'without' leaves out {len(excl)} problems (validators that reject official tests, and 469_D)")
PRIMARY = {("DAPO7", "DAPO2", "easy", ("1", "2"), "all", 8): "A (DAPO 7)",
           ("DAPO5", "DAPO2", "hard_fast", ("1", "2"), "all", 32): "B (DAPO 5)"}


def mean_pk(models, key, k):
    v = [passk(m[key][2], m[key][3], k) for m in models]
    return None if None in v else sum(v) / len(v)


def compare(b_name, a_name, cat, sets, ver, rng):
    A, B = M[a_name], M[b_name]
    keys = [key for key, v in A[0].items() if key[0] in sets and v[0] == cat
            and (ver == "all" or v[1] not in excl) and all(key in m for m in A + B)]
    probs = sorted({A[0][key][1] for key in keys}); pi = {p: i for i, p in enumerate(probs)}
    title = f"--- {b_name} mean - {a_name} mean | test {cat} [{ver}] | set(s) {'+'.join(sets)}"
    if not probs:
        print(f"\n{title}: no targets"); return
    W = boot_weights(len(probs), args.draws, rng)
    print(f"\n{title}: {len(keys)} targets / {len(probs)} problems")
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
        prim = PRIMARY.get((b_name, a_name, cat, sets, ver, k))
        tag = ""
        if prim:
            sig = "SIGNIFICANT (97% excludes 0)" if (l97 > 0 or h97 < 0) else "not significant (97% includes 0)"
            tag = f"   <== PRIMARY {prim}  {sig}"
        print(f"  {k:>3}  {100*SA.sum()/NN.sum():6.1f}  {100*SB.sum()/NN.sum():6.1f}   {100*d:+5.2f}  "
              f"[{100*l95:+5.2f}, {100*h95:+5.2f}]  [{100*l97:+5.2f}, {100*h97:+5.2f}]  {(bd <= 0).mean():.4f}{tag}")


def table(title, models, cat, sets):
    print(f"\n--- {title}: pass@k (%), test {cat}, set(s) {'+'.join(sets)}, mean of seeds, all targets")
    print(f"  {'model':<8}" + "".join(f"{'k=' + str(k):>8}" for k in KS) + "   targets")
    for name, ms in models.items():
        keys = [key for key, v in ms[0].items() if key[0] in sets and v[0] == cat]
        vals = [np.mean([mean_pk(ms, key, k) for key in keys]) for k in KS]
        print(f"  {name:<8}" + "".join(f"{100*v:8.1f}" for v in vals) + f"   {len(keys)}")


rng = np.random.default_rng(0)
print("\n==================== PRIMARY A (pre-registered 2026-12-10 22:52) ====================")
compare("DAPO7", "DAPO2", "easy", ("1", "2"), "all", rng)
print("\n==================== PRIMARY B (pre-registered 2026-12-10 23:02) ====================")
compare("DAPO5", "DAPO2", "hard_fast", ("1", "2"), "all", rng)
print("\n==================== SECONDARY ====================")
for b in ("DAPO7", "DAPO5"):
    other = "hard_fast" if b == "DAPO7" else "easy"
    compare(b, "DAPO2", other, ("1", "2"), "all", rng)
    for cat in ("easy", "hard_fast"):
        compare(b, "DAPO2", cat, ("2",), "all", rng)
        compare(b, "DAPO2", cat, ("1", "2"), "without", rng)
        compare(b, "SFT", cat, ("1", "2"), "all", rng)
for cat in ("hard_fast", "easy"):
    table("pooled", M, cat, ("1", "2"))
base_p = path(args.dir2, args.base)
if os.path.exists(base_p):
    Mb = dict(M); Mb["BASE"] = [model(args.base, sets=(("2", "dir2"),))]
    for cat in ("hard_fast", "easy"):
        table("second set only, with the base model (descriptive)", Mb, cat, ("2",))
else:
    print(f"\n(base model file not found: {base_p})")
print("\n==================== CHECK: must reproduce pooled_stats.py (DAPO 6 - SFT, hard, k=8: +1.56) ====================")
compare("DAPO6", "SFT", "hard_fast", ("1", "2"), "all", rng)
print("\nPrimary rule: each primary is significant only if its two-sided 97% interval excludes 0. Everything else is secondary.")

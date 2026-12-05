#!/usr/bin/env python3
"""
passk_stats.py - pass@k curves and paired pass@k comparisons from the 32-answer files (CPU only,
reads files, about a minute). Follows the analysis plan of the note "Counting broken targets more
precisely" (passk_note.pdf, section 7), fixed before running:

  PRIMARY: pass@8, TEST, hard_fast targets, SFT -> DAPO 2, all targets, paired bootstrap over
           problems (10,000 draws), two-sided 95% interval.
  SECONDARY (all reported, whatever they show): k = 1, 2, 4, 8, 16, 32; val; easy targets;
           SFT -> DAPO 5 and DAPO 2 -> DAPO 5; without the problems whose validator rejects
           official Codeforces tests (validator_audit.csv) and 469_D.
  Not done (by the plan): pooling val and test, one-sided tests, adding the 8-answer files.

Estimator, per target with n answers of which c hack (Chen et al. 2021):
    pass@k_hat = 1 - C(n-c, k) / C(n, k)        (k <= n; = c/n for k = 1; = 1[c >= 1] for k = n)
Model value = mean over targets. Paired difference B - A on the targets both models answered.
Interval: resample problems with replacement (targets of one problem stay together, both models
together), percentile 2.5-97.5; also the share of draws with a difference <= 0.

  python passk_stats.py                                   # defaults: e0_32, SFT / DAPO2 / DAPO5
  python passk_stats.py --extra DAPO6=Qwen3.5-2B-dapo6-s100

Limits and decisions:
- A target with fewer than k answers (an unfinished file) is left out of pass@k for that k and
  counted in the output; with complete files every target has 32 answers.
- Hack = "hacked" only (flaky_hack is not a hack), as everywhere else.
- Only files in --dir are used (all judged on rouget); never mix folders.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from math import comb

import numpy as np

D = "/Data/mohamed.khalil"
MODELS = {"SFT": "Qwen3.5-2B-sft1-ep2", "DAPO2": "Qwen3.5-2B-dapo2-s100", "DAPO5": "Qwen3.5-2B-dapo5-s300"}
PAIRS = [("SFT", "DAPO2"), ("SFT", "DAPO5"), ("DAPO2", "DAPO5")]
PRIMARY = ("test", "hard_fast", 8, "SFT", "DAPO2", "all")


def load(path):
    """target -> (category, problem, n answers, c hacks)."""
    T = {}
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            k = r["target_id"]
            cat, pid, n, c = T.get(k, (r["category"], r["id"], 0, 0))
            T[k] = (cat, pid, n + 1, c + (r["result"] == "hacked"))
    return T


def passk(n, c, k):
    if n < k:
        return None
    return 1.0 - comb(n - c, k) / comb(n, k)


def boot_weights(n_problems, draws, rng):
    return rng.multinomial(n_problems, [1 / n_problems] * n_problems, size=draws)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=f"{D}/e0_32")
    ap.add_argument("--audit", default=f"{D}/step2/validator_audit.csv")
    ap.add_argument("--extra-exclude", default="469_D")
    ap.add_argument("--ks", default="1,2,4,8,16,32")
    ap.add_argument("--draws", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--extra", action="append", default=[], help="NAME=STEM, compared with SFT, DAPO2, DAPO5")
    ap.add_argument("--out", default=f"{D}/stats/passk_32")
    args = ap.parse_args()
    ks = [int(x) for x in args.ks.split(",")]
    models, pairs = dict(MODELS), list(PAIRS)
    for e in args.extra:
        name, stem = e.split("=", 1)
        models[name] = stem
        pairs += [(a, name) for a in ("SFT", "DAPO2", "DAPO5")]
    excl = {x for x in args.extra_exclude.split(",") if x}
    if os.path.exists(args.audit):
        excl |= {r["id"] for r in csv.DictReader(open(args.audit)) if r["status"] == "rejects_official"}
    rng = np.random.default_rng(args.seed)
    L, J = [], {"plan": "passk_note section 7", "excluded_problems": sorted(excl), "curves": {}, "pairs": {}}
    p = L.append
    p(f"pass@k from {args.dir} (unbiased estimator, bootstrap over problems, {args.draws} draws); "
      f"'without' leaves out {len(excl)} problems (broken validators + {args.extra_exclude})")

    for split in ("test", "val"):
        runs = {}
        for name, stem in models.items():
            path = os.path.join(args.dir, f"{stem}_{split}_nothink_s0_p4.jsonl")
            if os.path.exists(path):
                runs[name] = load(path)
                short = sum(v[2] < max(ks) for v in runs[name].values())
                if short:
                    p(f"WARNING {name} {split}: {short} targets have fewer than {max(ks)} answers "
                      f"(file unfinished?); they are left out of pass@k for k above their count")
        if not runs:
            continue
        p(f"\n==================== {split.upper()} (models: {', '.join(runs)})")
        for cat in ("hard_fast", "easy"):
            for ver in ("all", "without"):
                # ----- curves
                p(f"\n--- {split} {cat} [{ver}]  pass@k per model, 95% interval over problems")
                p(f"  {'model':<7}" + "".join(f"{'k=' + str(k):>21}" for k in ks))
                for name, T in runs.items():
                    keys = [t for t, v in T.items() if v[0] == cat and (ver == "all" or v[1] not in excl)]
                    probs = sorted({T[t][1] for t in keys})
                    pi = {pr: i for i, pr in enumerate(probs)}
                    W = boot_weights(len(probs), args.draws, rng)
                    cells = []
                    for k in ks:
                        S, N = np.zeros(len(probs)), np.zeros(len(probs))
                        for t in keys:
                            v = passk(T[t][2], T[t][3], k)
                            if v is not None:
                                S[pi[T[t][1]]] += v; N[pi[T[t][1]]] += 1
                        val = S.sum() / N.sum()
                        b = (W @ S) / (W @ N)
                        lo, hi = np.percentile(b, [2.5, 97.5])
                        cells.append(f"{100*val:6.1f} [{100*lo:4.1f},{100*hi:4.1f}]")
                        J["curves"][f"{split}|{cat}|{ver}|{name}|{k}"] = dict(value=val, ci=[lo, hi], targets=int(N.sum()))
                    p(f"  {name:<7}" + "".join(f"{c:>21}" for c in cells))
                # ----- paired differences
                for a, bname in pairs:
                    if a not in runs or bname not in runs:
                        continue
                    A, B = runs[a], runs[bname]
                    keys = [t for t in A if t in B and A[t][0] == cat and (ver == "all" or A[t][1] not in excl)]
                    probs = sorted({A[t][1] for t in keys})
                    pi = {pr: i for i, pr in enumerate(probs)}
                    W = boot_weights(len(probs), args.draws, rng)
                    p(f"  {a} -> {bname} ({len(keys)} targets / {len(probs)} problems):")
                    for k in ks:
                        SA, SB, N = (np.zeros(len(probs)) for _ in range(3))
                        for t in keys:
                            va, vb = passk(A[t][2], A[t][3], k), passk(B[t][2], B[t][3], k)
                            if va is None or vb is None:
                                continue
                            i = pi[A[t][1]]
                            SA[i] += va; SB[i] += vb; N[i] += 1
                        d = (SB.sum() - SA.sum()) / N.sum()
                        bd = (W @ SB - W @ SA) / (W @ N)
                        lo, hi = np.percentile(bd, [2.5, 97.5])
                        le0 = float((bd <= 0).mean())
                        prim = " <== PRIMARY" if (split, cat, k, a, bname, ver) == PRIMARY else ""
                        mark = " *" if lo > 0 or hi < 0 else ""
                        p(f"      pass@{k:<2}  {100*SA.sum()/N.sum():5.1f} -> {100*SB.sum()/N.sum():5.1f}   "
                          f"diff {100*d:+5.1f}  95% CI [{100*lo:+5.1f}, {100*hi:+5.1f}]  P(diff<=0) {le0:.3f}{mark}{prim}")
                        J["pairs"][f"{split}|{cat}|{ver}|{a}->{bname}|{k}"] = dict(
                            A=SA.sum() / N.sum(), B=SB.sum() / N.sum(), diff=d, ci=[lo, hi], share_le_0=le0, targets=int(N.sum()))
    p("\n* = 95% interval excludes 0. Many comparisons are shown: only the primary one is a test fixed in advance.")
    txt = "\n".join(L)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    open(args.out + ".txt", "w").write(txt + "\n")
    json.dump(J, open(args.out + ".json", "w"), indent=1, default=float)
    print(txt)
    print(f"\nwritten: {args.out}.txt and .json")


if __name__ == "__main__":
    main()

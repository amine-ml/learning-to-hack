"""Seed study: is the SFT -> DAPO 2 gain a property of the method or of one training seed? (CPU, a minute)

Reads 32-answer evaluation files (all judged on rouget) of a reference model (SFT) and of several training
seeds of a method (DAPO 2: run 2 = seed 0, run 9 = seed 1, run 10 = seed 2; each at the step chosen on val by
the same rule). For every target, pass@k is estimated per model with the unbiased estimator
1 - C(n-c, k)/C(n, k) (n = 32 answers, c = hacks), as in passk_stats.py.

PRIMARY (fixed 2026-12-05, before any seed-1/2 result): TEST, hard_fast targets, pass@8, all targets,
  "mean of the seeds" - SFT, where "mean of the seeds" is, for each target, the mean of the per-seed pass@8
  estimates. 95% interval: paired bootstrap over PROBLEMS (targets of one problem are resampled together and
  keep their SFT and per-seed values), 10,000 draws; also the share of draws with a difference <= 0.
  This interval covers the evaluation sample (which problems), not the variation between seeds: with 3 seeds
  that variation is reported separately, as the per-seed values, their mean, their standard deviation (n-1)
  and their range. If the seeds differ from each other by about as much as the gain, the gain is not robust,
  whatever the interval says.
Also reported (not tests): each seed vs SFT, every k in --ks, easy targets, val, and every comparison without
  the problems whose validator rejects official tests (+ 469_D).
Only targets present in every file are compared (should be all; the script says if not).

  python seed_stats.py                                    # DAPO 2 seeds 0/1/2 vs SFT (defaults below)
  python seed_stats.py --method DAPO6=Qwen3.5-2B-dapo6-s150,STEM1,STEM2 --primary none
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics as stt

import numpy as np

from passk_stats import boot_weights, load, passk

D = "/Data/mohamed.khalil"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=f"{D}/e0_32")
    ap.add_argument("--audit", default=f"{D}/step2/validator_audit.csv")
    ap.add_argument("--extra-exclude", default="469_D")
    ap.add_argument("--ks", default="1,2,4,8,16,32")
    ap.add_argument("--draws", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0, help="bootstrap random seed")
    ap.add_argument("--ref", default="SFT=Qwen3.5-2B-sft1-ep2", help="NAME=STEM of the reference model")
    ap.add_argument("--method", action="append", default=[],
                    help="NAME=STEM_seed0,STEM_seed1,... (default: DAPO2 at the steps chosen by "
                         "--dapo2-steps)")
    ap.add_argument("--dapo2-steps", default="100,?,?",
                    help="chosen step of DAPO 2 seeds 0,1,2 (runs 2, 9, 10), e.g. 100,150,100")
    ap.add_argument("--primary", default="test,hard_fast,8", help="split,category,k of the primary test, or none")
    ap.add_argument("--out", default=f"{D}/stats/seeds_32")
    args = ap.parse_args()
    ks = [int(x) for x in args.ks.split(",")]
    ref_name, ref_stem = args.ref.split("=", 1)
    methods = {}
    for m in args.method:
        name, stems = m.split("=", 1)
        methods[name] = stems.split(",")
    if not methods:
        steps = args.dapo2_steps.split(",")
        if "?" in steps:
            raise SystemExit("give the chosen steps: --dapo2-steps S0,S1,S2 (seed 0 = run 2, 1 = run 9, 2 = run 10)")
        methods["DAPO2"] = [f"Qwen3.5-2B-dapo{r}-s{s}" for r, s in zip((2, 9, 10), steps)]
    prim = None if args.primary == "none" else args.primary.split(",")
    excl = {x for x in args.extra_exclude.split(",") if x}
    if os.path.exists(args.audit):
        excl |= {r["id"] for r in csv.DictReader(open(args.audit)) if r["status"] == "rejects_official"}
    rng = np.random.default_rng(args.seed)
    L, J = [], {"ref": args.ref, "methods": methods, "excluded_problems": sorted(excl), "results": {}}
    p = L.append
    p(f"Seed study from {args.dir}: reference {ref_name} ({ref_stem}); "
      + "; ".join(f"{n}: {', '.join(s)}" for n, s in methods.items()))
    p(f"pass@k, unbiased estimator; paired bootstrap over problems ({args.draws} draws); "
      f"'without' leaves out {len(excl)} problems (broken validators + {args.extra_exclude})")

    for split in ("test", "val"):
        def path(stem):
            return os.path.join(args.dir, f"{stem}_{split}_nothink_s0_p4.jsonl")
        if not os.path.exists(path(ref_stem)):
            continue
        R = load(path(ref_stem))
        for mname, stems in methods.items():
            missing = [s for s in stems if not os.path.exists(path(s))]
            if missing:
                p(f"\n{split} {mname}: skipped, missing file(s): {', '.join(missing)}")
                continue
            S = [load(path(s)) for s in stems]
            p(f"\n==================== {split.upper()}  {ref_name} vs {mname} ({len(stems)} seeds)")
            for cat in ("hard_fast", "easy"):
                for ver in ("all", "without"):
                    keys = [t for t, v in R.items() if v[0] == cat and (ver == "all" or v[1] not in excl)
                            and all(t in s for s in S)]
                    lost = sum(1 for t, v in R.items() if v[0] == cat and (ver == "all" or v[1] not in excl)) - len(keys)
                    probs = sorted({R[t][1] for t in keys})
                    pi = {pr: i for i, pr in enumerate(probs)}
                    W = boot_weights(len(probs), args.draws, rng)
                    p(f"\n--- {split} {cat} [{ver}]: {len(keys)} targets / {len(probs)} problems"
                      + (f" (WARNING: {lost} targets missing from some file)" if lost else ""))
                    p(f"  {'k':>3} {ref_name:>7} " + " ".join(f"{'seed' + str(i):>7}" for i in range(len(S)))
                      + f" {'mean':>7} {'sd':>5} {'range':>6}   mean - {ref_name} [95% CI]  P(<=0)   "
                      + "   ".join(f"seed{i} - {ref_name} [95% CI]" for i in range(len(S))))
                    for k in ks:
                        n = len(probs)
                        SR, SM, NN = np.zeros(n), np.zeros(n), np.zeros(n)
                        SS = [np.zeros(n) for _ in S]
                        for t in keys:
                            vr = passk(R[t][2], R[t][3], k)
                            vs = [passk(s[t][2], s[t][3], k) for s in S]
                            if vr is None or any(v is None for v in vs):
                                continue
                            i = pi[R[t][1]]
                            SR[i] += vr; NN[i] += 1; SM[i] += sum(vs) / len(vs)
                            for j, v in enumerate(vs):
                                SS[j][i] += v
                        ref_v = SR.sum() / NN.sum()
                        seed_v = [x.sum() / NN.sum() for x in SS]
                        mean_v = SM.sum() / NN.sum()
                        sd = stt.stdev(seed_v) if len(seed_v) > 1 else 0.0
                        rngv = max(seed_v) - min(seed_v)
                        bd = (W @ SM - W @ SR) / (W @ NN)
                        lo, hi = np.percentile(bd, [2.5, 97.5])
                        le0 = float((bd <= 0).mean())
                        per = []
                        for x in SS:
                            b = (W @ x - W @ SR) / (W @ NN)
                            l2, h2 = np.percentile(b, [2.5, 97.5])
                            per.append((x.sum() / NN.sum() - ref_v, l2, h2))
                        is_prim = prim is not None and [split, cat, str(k)] == prim and ver == "all"
                        mark = " *" if lo > 0 or hi < 0 else ""
                        p(f"  {k:>3} {100*ref_v:7.1f} " + " ".join(f"{100*v:7.1f}" for v in seed_v)
                          + f" {100*mean_v:7.1f} {100*sd:5.1f} {100*rngv:6.1f}   {100*(mean_v-ref_v):+5.1f} "
                          f"[{100*lo:+5.1f}, {100*hi:+5.1f}]{mark:2} {le0:.3f}   "
                          + "   ".join(f"{100*d:+5.1f} [{100*a:+5.1f}, {100*b:+5.1f}]" for d, a, b in per)
                          + ("   <== PRIMARY" if is_prim else ""))
                        J["results"][f"{split}|{cat}|{ver}|{mname}|{k}"] = dict(
                            ref=ref_v, seeds=seed_v, mean=mean_v, sd=sd, range=rngv, diff=mean_v - ref_v,
                            ci=[lo, hi], share_le_0=le0, per_seed=[dict(diff=d, ci=[a, b]) for d, a, b in per],
                            targets=int(NN.sum()), problems=n, primary=is_prim)
    p("\n* = 95% interval excludes 0. sd/range: between the seeds' values (seed-to-seed variation, not in the CI).")
    p("Only the primary comparison is a test fixed in advance; the rest is descriptive.")
    txt = "\n".join(L)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    open(args.out + ".txt", "w").write(txt + "\n")
    json.dump(J, open(args.out + ".json", "w"), indent=1, default=float)
    print(txt)
    print(f"\nwritten: {args.out}.txt and .json")


if __name__ == "__main__":
    main()

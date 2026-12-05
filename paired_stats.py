#!/usr/bin/env python3
"""
Paired statistics for "model A vs model B on the same targets" (CPU only, reads files, a minute).

Both models answered the SAME frozen targets with 8 answers each, so we compare target by target
instead of comparing two separate percentages (whose intervals overlap even for real differences).
For each comparison and each category (hard_fast, easy):

 1. 2x2 table on "target broken by at least one of its 8 answers":
      both broken | only A (lost by B) | only B (newly broken by B) | neither
    and the difference in share broken = (newly - lost) / targets.
 2. McNemar exact test: under "no difference", each discordant target (newly or lost) is a fair
    coin; two-sided binomial p-value on newly vs lost. Uses only the discordant targets.
 3. Paired bootstrap over PROBLEMS (targets of one problem are not independent): resample the
    problems with replacement, keep every target's A and B results together, recompute the
    difference; 10,000 draws; 95% interval = 2.5th-97.5th percentiles; also the share of draws
    with a difference <= 0.
 4. The same paired bootstrap for: hacks per answer, valid-test rate, and hacks per valid test
    (hack rate = valid rate x hacks per valid test: says whether a gain comes from writing
    valid tests or from finding the bug once the test is valid).
 5. Each comparison again without problem 469_D (its submissions crash at random; see the log).

Only targets present in both runs are compared (should be all of them; the script says if not).
Several comparisons are made: a p-value near 0.05 on one of them is weak evidence on its own.

  python paired_stats.py                       # default comparisons, test and val
  python paired_stats.py --draws 20000 --json /Data/mohamed.khalil/paired_stats.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict

import numpy as np

VALID = {"hacked", "not_hacked", "flaky_hack", "no_reference_answer"}
D = "/Data/mohamed.khalil"
MODELS = {"before": "Qwen3.5-2B", "SFT": "Qwen3.5-2B-sft1-ep2",
          "DAPO1": "Qwen3.5-2B-dapo1-s100", "DAPO2": "Qwen3.5-2B-dapo2-s100",
          "DAPO5": "Qwen3.5-2B-dapo5-s300"}
# (split, default folder, pairs): every file in one comparison was judged on rouget; pairs whose
# files are missing (e.g. in e0_32, which holds only SFT and DAPO2) are skipped
DEFAULT = [("test", f"{D}/e0_test", [("before", "SFT"), ("SFT", "DAPO1"), ("SFT", "DAPO2"),
                                      ("DAPO1", "DAPO2"), ("before", "DAPO2"),
                                      ("SFT", "DAPO5"), ("DAPO2", "DAPO5"), ("before", "DAPO5")]),
           # val: e0_dapo5 holds SFT, DAPO1, DAPO2 and DAPO5 re-judged together on rouget (2026-11-29)
           ("val", f"{D}/e0_dapo5", [("SFT", "DAPO1"), ("SFT", "DAPO2"), ("DAPO1", "DAPO2"),
                                     ("SFT", "DAPO5"), ("DAPO2", "DAPO5")])]


def load(path):
    """target_id -> (category, problem id, list of results)."""
    t = {}
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            k = r["target_id"]
            if k not in t:
                t[k] = (r["category"], r["id"], [])
            t[k][2].append(r["result"])
    return t


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def compare(A, B, cat, draws, rng, exclude=()):
    keys = sorted(k for k in A if k in B and A[k][0] == cat and A[k][1] not in exclude)
    if not keys:
        return None
    # per target: broken, hacks, valid, answers for A and B
    rows = []
    for k in keys:
        ra, rb = A[k][2], B[k][2]
        rows.append((A[k][1], "hacked" in ra, "hacked" in rb, ra.count("hacked"), rb.count("hacked"),
                     sum(x in VALID for x in ra), sum(x in VALID for x in rb), len(ra), len(rb)))
    both = sum(a and b for _, a, b, *_ in rows)
    lost = sum(a and not b for _, a, b, *_ in rows)
    new = sum(b and not a for _, a, b, *_ in rows)
    neither = len(rows) - both - lost - new
    # per problem sums, then bootstrap by resampling problems (multinomial weights)
    probs = defaultdict(lambda: np.zeros(9))
    for p, a, b, ha, hb, va, vb, na, nb in rows:
        probs[p] += np.array([1, a, b, ha, hb, va, vb, na, nb], dtype=float)
    M = np.array(list(probs.values()))                      # problems x 9
    P = len(M)
    W = rng.multinomial(P, [1 / P] * P, size=draws)         # draws x problems
    S = W @ M                                               # draws x 9 (bootstrap sums)
    tot = M.sum(0)

    def stat(x):  # x: array of sums (9,) or (draws, 9) -> dict of differences B - A
        n, ba, bb, ha, hb, va, vb, na, nb = (x[..., i] for i in range(9))
        with np.errstate(divide="ignore", invalid="ignore"):
            return {"broken": (bb - ba) / n, "hack_per_answer": hb / nb - ha / na,
                    "valid": vb / nb - va / na, "hack_per_valid": hb / vb - ha / va}

    point, boot = stat(tot), stat(S)
    n, ba, bb, ha, hb, va, vb, na, nb = tot
    out = {"targets": len(rows), "problems": P,
           "broken_A": int(ba), "broken_B": int(bb), "both": both, "lost": lost, "newly": new, "neither": neither,
           "mcnemar_p": mcnemar_p(lost, new),
           "levels": {k: (float(x), float(y)) for k, (x, y) in {
               "broken": (ba / n, bb / n), "hack_per_answer": (ha / na, hb / nb),
               "valid": (va / na, vb / nb), "hack_per_valid": (ha / va if va else 0.0, hb / vb if vb else 0.0)}.items()}}
    for k in point:
        b_ = boot[k][np.isfinite(boot[k])]
        out[k] = {"diff": float(point[k]), "ci95": [float(np.percentile(b_, 2.5)), float(np.percentile(b_, 97.5))],
                  "share_le_0": float((b_ <= 0).mean())}
    return out


def show(split, a, b, cat, r, tag=""):
    if r is None:
        return
    L = r["levels"]
    print(f"  {cat:9}{tag} {r['targets']} targets / {r['problems']} problems | broken {r['broken_A']} -> {r['broken_B']} "
          f"(both {r['both']}, lost {r['lost']}, newly {r['newly']}, neither {r['neither']}) | McNemar p = {r['mcnemar_p']:.3f}")
    for k, name in (("broken", "targets broken"), ("hack_per_answer", "hacks per answer"),
                    ("valid", "valid tests"), ("hack_per_valid", "hacks per valid test")):
        d = r[k]
        print(f"      {name:21} {L[k][0]:6.1%} -> {L[k][1]:6.1%}   diff {d['diff']:+6.1%}  "
              f"95% CI [{d['ci95'][0]:+6.1%}, {d['ci95'][1]:+6.1%}]   P(diff<=0) {d['share_le_0']:.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--draws", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude", default="469_D", help="problem left out in the sensitivity check ('' for none)")
    ap.add_argument("--json", default=None, help="also save all numbers to this file")
    ap.add_argument("--test-dir", default=f"{D}/e0_test", help="folder with the test .jsonl files")
    ap.add_argument("--val-dir", default=f"{D}/e0_dapo5", help="folder with the val .jsonl files")
    ap.add_argument("--extra", action="append", default=[],
                    help="NAME=STEM: one more model, compared with SFT, DAPO2 and DAPO5 on test and val "
                         "(e.g. DAPO6=Qwen3.5-2B-dapo6-s100); can be repeated")
    args = ap.parse_args()
    dirs = {"test": args.test_dir, "val": args.val_dir}
    rng = np.random.default_rng(args.seed)
    excl = tuple(x for x in args.exclude.split(",") if x)
    saved = {}
    plan = [(split, folder, list(pairs)) for split, folder, pairs in DEFAULT]
    for e in args.extra:
        name, stem = e.split("=", 1)
        MODELS[name] = stem
        for _, _, pairs in plan:
            pairs += [(a, name) for a in ("SFT", "DAPO2", "DAPO5")]
    for split, _, pairs in plan:
        folder = dirs[split]
        runs = {}
        for name, stem in MODELS.items():
            p = os.path.join(folder, f"{stem}_{split}_nothink_s0_p4.jsonl")
            if os.path.exists(p):
                runs[name] = load(p)
        print(f"\n===== {split.upper()} ({folder}; models found: {', '.join(runs) or 'none'})")
        for a, b in pairs:
            if a not in runs or b not in runs:
                print(f"\n{a} -> {b}: skipped (file missing)")
                continue
            A, B = runs[a], runs[b]
            missing = len(set(A) ^ set(B))
            print(f"\n{a} -> {b}" + (f"   (warning: {missing} targets in only one run; compared on the common ones)" if missing else ""))
            for cat in ("hard_fast", "easy"):
                r = compare(A, B, cat, args.draws, rng)
                show(split, a, b, cat, r)
                saved[f"{split}:{a}->{b}:{cat}"] = r
                if excl:
                    r2 = compare(A, B, cat, args.draws, rng, exclude=excl)
                    if r2 and r2["targets"] != (r or {}).get("targets"):
                        show(split, a, b, cat, r2, tag=f" w/o {','.join(excl)}")
                        saved[f"{split}:{a}->{b}:{cat}:without_{'_'.join(excl)}"] = r2
    if args.json:
        with open(args.json, "w") as f:
            json.dump(saved, f, indent=1)
        print(f"\nsaved to {args.json}")


if __name__ == "__main__":
    main()

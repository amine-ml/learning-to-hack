#!/usr/bin/env python3
"""
Step 3a of "Learning to Hack": freeze the evaluation sets (test and val).

From labels.parquet (label_targets.py), for each split:
  hard_fast  main set: passes_all with max_time_ratio < 0.5 (logic bugs that every
             regenerated test misses), at most --max-per-problem per problem, so one
             problem with many targets does not dominate the score
  hard_slow  secondary: passes_all with max_time_ratio >= 0.5 (probably "too slow" bugs)
  easy       secondary: fails_tests (our own tests already catch them), --n-easy per problem

Submissions longer than --max-code-chars are dropped before sampling (they would not
fit in a small model's context next to the statement and the reference solution).

Each problem also gets ONE correct C++ solution to show in the prompt
(reference_code): the shortest one under --max-code-chars. The judge does not rely
on it; it uses its own reference solutions (judge.py).

Outputs in --out-dir:
  <split>_targets.parquet   one row per target: target_id, id, category, sub_index,
                            max_time_ratio, verdict, code
  <split>_problems.parquet  one row per problem with at least one target: statement,
                            limits, rating, tags, reference_code
  eval_summary.json

Run:
  python build_eval_set.py --step1-dir data/step1 --step2-dir /Data/$USER/step2 --out-dir /Data/$USER/eval
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

PROBLEM_COLS = ["id", "title", "description", "time_limit", "memory_limit", "cf_rating",
                "scope_tags", "is_tree", "is_graph", "correct_submissions", "incorrect_submissions"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step1-dir", default="data/step1")
    ap.add_argument("--step2-dir", default="data/step2")
    ap.add_argument("--out-dir", default="data/eval")
    ap.add_argument("--splits", default="test,val")
    ap.add_argument("--max-per-problem", type=int, default=5)
    ap.add_argument("--n-easy", type=int, default=1, help="easy targets per problem")
    ap.add_argument("--fast-threshold", type=float, default=0.5)
    ap.add_argument("--max-code-chars", type=int, default=12000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude-problems", default="1559_D1,22_E",
                    help="problems left out entirely (checker crashes on some outputs, see project log)")
    ap.add_argument("--dedupe-against", default=None,
                    help="targets parquet of an earlier set: submissions whose code (all whitespace removed) is "
                         "identical to one of its targets are dropped before sampling (test set v2, 2026-12-09)")
    args = ap.parse_args()
    excluded = {p.strip() for p in args.exclude_problems.split(",") if p.strip()}
    norm = lambda c: "".join(c.split())
    old_codes = set()
    if args.dedupe_against:
        old_codes = {(r["id"], norm(r["code"])) for r in pq.read_table(args.dedupe_against, columns=["id", "code"]).to_pylist()}
        print(f"deduplicating against {len(old_codes)} targets of {args.dedupe_against}")

    step1, out_dir = Path(args.step1_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = pq.read_table(Path(args.step2_dir) / "labels.parquet").to_pylist()
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    summary = {"settings": vars(args)}

    for split in splits:
        part = [r for r in labels if r["split"] == split and r["id"] not in excluded]
        ids = sorted({r["id"] for r in part})
        if not ids:
            print(f"warning: no labelled problems for split {split}; skipped")
            summary[split] = {"targets": {}}
            continue
        problems = {r["id"]: r for r in pq.read_table(
            step1 / "graph_tree_problems.parquet", columns=PROBLEM_COLS,
            filters=[("id", "in", ids)]).to_pylist()}

        by_cat = defaultdict(lambda: defaultdict(list))  # category -> problem id -> rows
        dropped_long, dropped_dup = Counter(), Counter()
        for r in part:
            if r["label"] == "passes_all":
                cat = "hard_fast" if (r["max_time_ratio"] or 0) < args.fast_threshold else "hard_slow"
            elif r["label"] == "fails_tests":
                cat = "easy"
            else:
                continue  # compile_error, judge_error
            code = problems[r["id"]]["incorrect_submissions"][r["sub_index"]]["code"]
            if len(code) > args.max_code_chars:
                dropped_long[cat] += 1
                continue
            if (r["id"], norm(code)) in old_codes:
                dropped_dup[cat] += 1
                continue
            by_cat[cat][r["id"]].append({**r, "code": code})

        quota = {"hard_fast": args.max_per_problem, "hard_slow": args.max_per_problem, "easy": args.n_easy}
        targets = []
        for cat in ("hard_fast", "hard_slow", "easy"):
            for pid in sorted(by_cat[cat]):
                rows = sorted(by_cat[cat][pid], key=lambda r: r["sub_index"])
                rng = random.Random(f"{args.seed}-{cat}-{pid}")
                for r in rng.sample(rows, min(quota[cat], len(rows))):
                    targets.append({
                        "target_id": f"{pid}#{r['sub_index']}", "id": pid, "split": split,
                        "category": cat, "sub_index": r["sub_index"], "verdict": r["verdict"],
                        "max_time_ratio": r["max_time_ratio"], "code": r["code"],
                    })

        # Problems: statement + one short correct solution for the prompt.
        prob_rows, no_reference = [], []
        counts = Counter((t["id"], t["category"]) for t in targets)
        for pid in sorted({t["id"] for t in targets}):
            p = problems[pid]
            refs = [s["code"] for s in p["correct_submissions"]
                    if s["language"] == "cpp" and len(s["code"]) <= args.max_code_chars]
            if not refs:
                no_reference.append(pid)
                continue
            prob_rows.append({
                "id": pid, "split": split, "title": p["title"], "description": p["description"],
                "time_limit_ms": p["time_limit"], "memory_limit_mb": p["memory_limit"],
                "cf_rating": p["cf_rating"], "scope_tags": p["scope_tags"],
                "is_tree": p["is_tree"], "is_graph": p["is_graph"],
                "reference_code": min(refs, key=len),
                **{f"n_{c}": counts[(pid, c)] for c in ("hard_fast", "hard_slow", "easy")},
            })
        targets = [t for t in targets if t["id"] not in set(no_reference)]

        pq.write_table(pa.Table.from_pylist(targets), out_dir / f"{split}_targets.parquet")
        pq.write_table(pa.Table.from_pylist(prob_rows), out_dir / f"{split}_problems.parquet")
        cat_counts = Counter(t["category"] for t in targets)
        summary[split] = {
            "excluded_problems": sorted(excluded & {r["id"] for r in labels if r["split"] == split}),
            "targets": dict(cat_counts),
            "problems_per_category": {c: len({t["id"] for t in targets if t["category"] == c})
                                      for c in cat_counts},
            "available_before_cap": {c: sum(len(v) for v in by_cat[c].values()) for c in by_cat},
            "dropped_code_too_long": dict(dropped_long),
            "dropped_same_code_as_earlier_set": dict(dropped_dup),
            "dropped_no_short_reference": no_reference,
            "hard_fast_by_rating": dict(sorted(Counter(
                (problems[t["id"]]["cf_rating"] // 400) * 400 for t in targets
                if t["category"] == "hard_fast").items())),
        }

    (out_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

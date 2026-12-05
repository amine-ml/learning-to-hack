#!/usr/bin/env python3
"""
Step 2a of "Learning to Hack": split the graph/tree problems into train / val / test.

- The unit of the split is the duplicate group (`dup_group`), so two copies of the
  same statement (e.g. Div. 1 and Div. 2) never land on different sides.
- The split is stratified by Codeforces rating bucket (400-point buckets) and by
  structure (tree only / graph only / both), so each side keeps the same mix.

Input : graph_tree_index.parquet   (from build_graph_dataset.py)
Output: graph_tree_index_split.parquet  (same rows + a `split` column)
        split_stats.json

Run:
    python split_dataset.py --index data/step1/graph_tree_index.parquet --out-dir data/step1
"""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def rating_bucket(rating: int) -> str:
    if not rating:
        return "unknown"
    return str((rating // 400) * 400)


def structure(is_tree: bool, is_graph: bool) -> str:
    if is_tree and is_graph:
        return "both"
    return "tree" if is_tree else "graph"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", default="data/step1/graph_tree_index.parquet")
    ap.add_argument("--out-dir", default="data/step1")
    ap.add_argument("--val", type=float, default=0.10, help="fraction of groups for validation")
    ap.add_argument("--test", type=float, default=0.10, help="fraction of groups for test")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows = pq.read_table(args.index).to_pylist()
    print(f"{len(rows)} problems loaded")

    # 1. Build duplicate groups. A group takes the highest rating of its members
    #    and the union of their structures.
    groups = defaultdict(list)
    for r in rows:
        groups[r["dup_group"]].append(r)

    group_key = {}
    for g, members in groups.items():
        rating = max(m["cf_rating"] or 0 for m in members)
        is_tree = any(m["is_tree"] for m in members)
        is_graph = any(m["is_graph"] for m in members)
        group_key[g] = (rating_bucket(rating), structure(is_tree, is_graph))
    print(f"{len(groups)} duplicate groups")

    # 2. Stratified assignment of groups.
    strata = defaultdict(list)
    for g, key in group_key.items():
        strata[key].append(g)

    rng = random.Random(args.seed)
    assignment = {}
    for key in sorted(strata):
        gs = sorted(strata[key])          # sort first so the result only depends on the seed
        rng.shuffle(gs)
        n = len(gs)
        n_test = round(n * args.test)
        n_val = round(n * args.val)
        if n < 3:                          # too small to split: keep for training
            n_test = n_val = 0
        for i, g in enumerate(gs):
            if i < n_test:
                assignment[g] = "test"
            elif i < n_test + n_val:
                assignment[g] = "val"
            else:
                assignment[g] = "train"

    # 3. Write the split and check that no duplicate group crosses splits.
    for r in rows:
        r["split"] = assignment[r["dup_group"]]
        r["rating_bucket"] = group_key[r["dup_group"]][0]
        r["structure"] = group_key[r["dup_group"]][1]

    crossing = defaultdict(set)
    for r in rows:
        crossing[r["dup_group"]].add(r["split"])
    assert all(len(s) == 1 for s in crossing.values()), "a duplicate group crosses splits"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), out_dir / "graph_tree_index_split.parquet")

    # 4. Stats per split.
    stats = {}
    for split in ("train", "val", "test"):
        part = [r for r in rows if r["split"] == split]
        stats[split] = {
            "problems": len(part),
            "groups": len({r["dup_group"] for r in part}),
            "incorrect_submissions": sum(r["n_incorrect"] for r in part),
            "by_structure": dict(Counter(r["structure"] for r in part)),
            "by_rating_bucket": dict(sorted(
                Counter(r["rating_bucket"] for r in part).items(),
                key=lambda kv: (kv[0] == "unknown", int(kv[0]) if kv[0] != "unknown" else 0),
            )),
        }
    (out_dir / "split_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    print(f"Written {out_dir / 'graph_tree_index_split.parquet'}")


if __name__ == "__main__":
    main()

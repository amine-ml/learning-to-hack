#!/usr/bin/env python3
"""
sw_info.py - 2026-12-14. What StillWrong does not say about its problems, added from our own data, for the transfer
analysis. CPU, read-only on everything except its own outputs, under a minute. Run on rouget (it has our step1, step2
and evaluation sets):
  python sw_info.py --sw ~/sw/data --tags /Data/$USER/tags/problems_tags.parquet --out ~/sw/info
If the tags file is missing, make it first (internet, a few minutes; it also gives each problem's test-suite TPR/TNR):
  python tag_inventory.py --out-dir /Data/$USER/tags

Per StillWrong problem (OUT/sw_problems.csv) and per target (OUT/sw_targets.csv):
  tags, rating, tpr, tnr   Codeforces tags and CodeContests+ test-suite scores (tag_inventory.py's problems_tags.parquet)
  our_split                train / val / test if the problem is in OUR graph/tree data (data/step1/test_quality.parquet), else none
  core                     has a core tag (graphs or trees, as in tag_inventory.py)
  affinity                 max over the problem's tags of P(core | tag), computed on ALL tagged Codeforces problems of
                           CodeContests+ (how "graph-like" its most graph-like tag is); 0 for untagged problems
  group                    the pre-registered group (rule below, fixed 2026-12-14 before any StillWrong answer exists)
  in_our_sets (targets)    the same submission (problem, position in CodeContests+) is one of our own targets: val,
                           test set 1, test set 2, or a training target (train_set, if found)
Group rule, first match wins:
  seen      our_split = train: our models were trained on this problem -> left out of every transfer comparison
  our_val   our_split = val: used to choose steps -> left out of the transfer comparison, reported apart
  in_domain core tag, or our_split = test (our held-out graph/tree problems)
  near      no core tag, but at least one of NEAR_TAGS (graph algorithms named without the "graphs" tag)
  far       tagged, none of the above
  untagged  no Codeforces tags found -> reported apart (cannot be placed)
OUT/sw_report.txt: counts per group and half, tags of each group, overlaps, and what is still missing.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

CORE = {"graphs", "trees"}
NEAR_TAGS = {"dfs and similar", "shortest paths", "dsu", "graph matchings", "flows", "2-sat"}


def clean(tags):
    return sorted({str(t).strip().lower() for t in (tags or []) if t and not str(t).startswith("*")})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sw", required=True, help="converted StillWrong folder (sw_prepare.py)")
    ap.add_argument("--tags", required=True, help="problems_tags.parquet from tag_inventory.py")
    ap.add_argument("--step1", default="data/step1", help="our step1 folder (test_quality.parquet)")
    ap.add_argument("--sets", default="/Data/mohamed.khalil/eval/val_targets.parquet,/Data/mohamed.khalil/eval/test_targets.parquet,"
                                      "/Data/mohamed.khalil/eval_v2/test_targets.parquet",
                    help="our evaluation target files (comma list)")
    ap.add_argument("--train-set", default="/Data/mohamed.khalil/train_set/train_targets.parquet",
                    help="our training targets (skipped with a note if missing)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    sw, out = Path(args.sw).expanduser(), Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    notes = []

    probs = pq.read_table(sw / "eval/test_problems.parquet",
                          columns=["id", "title", "cf_rating", "sw_half", "checker_type", "n_stillwrong"]).to_pylist()
    targets = pq.read_table(sw / "eval/test_targets.parquet", columns=["target_id", "id", "sub_index", "sw_half"]).to_pylist()

    tagrows = pq.read_table(args.tags).to_pylist()
    tags = {r["id"]: clean(r.get("tags")) for r in tagrows}
    tpr = {r["id"]: (r.get("tpr"), r.get("tnr")) for r in tagrows}
    tagged_all = [t for t in tags.values() if t]
    p_core_all = sum(bool(CORE & set(t)) for t in tagged_all) / max(1, len(tagged_all))
    n_tag, n_tag_core = Counter(), Counter()
    for t in tagged_all:
        c = bool(CORE & set(t))
        for x in t:
            n_tag[x] += 1
            n_tag_core[x] += c
    p_core = {x: n_tag_core[x] / n_tag[x] for x in n_tag}

    q = Path(args.step1) / "test_quality.parquet"
    our_split = {}
    if q.exists():
        for r in pq.read_table(q, columns=["id", "split"]).to_pylist():
            our_split[r["id"]] = r["split"]
    else:
        notes.append(f"MISSING {q}: our_split unknown, so no problem can be marked seen/our_val (run from the repo folder)")

    ours = defaultdict(set)   # (pid, sub_index) -> {set names}
    for path in [p for p in args.sets.split(",") if p] + [args.train_set]:
        if not Path(path).exists():
            notes.append(f"not found, skipped: {path}")
            continue
        name = "/".join(Path(path).parts[-2:])
        for r in pq.read_table(path, columns=["id", "sub_index"]).to_pylist():
            ours[(r["id"], r["sub_index"])].add(name)

    rows = []
    for p in probs:
        t = tags.get(p["id"], [])
        split = our_split.get(p["id"], "none")
        core = bool(CORE & set(t))
        if split == "train":
            g = "seen"
        elif split == "val":
            g = "our_val"
        elif core or split == "test":
            g = "in_domain"
        elif NEAR_TAGS & set(t):
            g = "near"
        elif t:
            g = "far"
        else:
            g = "untagged"
        rows.append({"id": p["id"], "title": p["title"], "sw_half": p["sw_half"], "checker_type": p["checker_type"],
                     "rating": p["cf_rating"], "n_targets": p["n_stillwrong"], "tags": ";".join(t),
                     "tagged": bool(t), "core": core, "near_tags": ";".join(sorted(NEAR_TAGS & set(t))),
                     "affinity": round(max((p_core.get(x, 0.0) for x in t), default=0.0), 4),
                     "tpr": tpr.get(p["id"], (None, None))[0], "tnr": tpr.get(p["id"], (None, None))[1],
                     "our_split": split, "group": g})
    by_id = {r["id"]: r for r in rows}
    trows = []
    for t in targets:
        p = by_id[t["id"]]
        trows.append({"target_id": t["target_id"], "id": t["id"], "sub_index": t["sub_index"], "sw_half": t["sw_half"],
                      "group": p["group"], "affinity": p["affinity"], "rating": p["rating"],
                      "in_our_sets": ";".join(sorted(ours.get((t["id"], t["sub_index"]), [])))})

    for name, data in (("sw_problems.csv", rows), ("sw_targets.csv", trows)):
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)

    L = [f"StillWrong as converted: {len(rows)} problems, {len(trows)} targets. "
         f"P(core) over all tagged Codeforces problems of CodeContests+: {p_core_all:.3f} ({len(tagged_all)} problems)."]
    L.append(f"Core tags: {sorted(CORE)}; near tags (fixed 2026-12-14): {sorted(NEAR_TAGS)}")
    L.append("\nGROUPS (problems / targets; targets by Nour's half)")
    for g in ("seen", "our_val", "in_domain", "near", "far", "untagged"):
        ps = [r for r in rows if r["group"] == g]
        ts = [t for t in trows if t["group"] == g]
        L.append(f"  {g:10} {len(ps):4} problems {len(ts):5} targets   "
                 f"halves {dict(Counter(t['sw_half'] for t in ts))}")
    L.append("\nSAME SUBMISSION AS ONE OF OUR TARGETS (problem, position in CodeContests+):")
    c = Counter(t["in_our_sets"] for t in trows if t["in_our_sets"])
    L += [f"  {k}: {v}" for k, v in c.most_common()] or ["  none"]
    L.append("\nOUR SPLIT OF STILLWRONG PROBLEMS: " + str(dict(Counter(r["our_split"] for r in rows))))
    L.append("\nMOST COMMON TAGS PER GROUP (problems)")
    for g in ("in_domain", "near", "far"):
        cnt = Counter(x for r in rows if r["group"] == g for x in r["tags"].split(";") if x)
        L.append(f"  {g}: " + ", ".join(f"{k} {v}" for k, v in cnt.most_common(12)))
    L.append("\nAFFINITY (max P(core|tag)) of far problems, quartiles: " + str(
        sorted(r["affinity"] for r in rows if r["group"] == "far")[::max(1, sum(r['group'] == 'far' for r in rows) // 4)]))
    L.append("\nSTILL MISSING after this script:")
    L.append(f"  - untagged problems: {sum(not r['tagged'] for r in rows)}")
    L.append(f"  - test-suite scores (TPR/TNR) missing: {sum(r['tpr'] is None for r in rows)} problems")
    L.append("  - running times of the targets on their tests (our hard_fast / hard_slow split): not measured;"
             " every target is 'stillwrong'")
    L += ["  - " + n for n in notes]
    rep = "\n".join(L)
    (out / "sw_report.txt").write_text(rep + "\n")
    print(rep)
    print(f"\nwrote {out}/sw_problems.csv, sw_targets.csv, sw_report.txt")


if __name__ == "__main__":
    main()

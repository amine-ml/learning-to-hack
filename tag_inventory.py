#!/usr/bin/env python3
"""
tag_inventory.py - which Codeforces tags in CodeContests+ have the most usable problems, and which
tags form a family with graphs/trees. CPU only, reads only the columns it needs from Hugging Face
(no tests, no submission code), takes a few minutes. Same reading method as inventory_ccplus.py.

What it measures, per Codeforces tag:
  n            problems with the tag (Codeforces problems in CodeContests+ that have tags)
  usable       TPR >= --tpr (1x config) and >= 1 wrong C++ submission  (same keep rule as before)
  usable20     usable and >= --min-wrong wrong C++ submissions (enough to label val/test problems)
  P(core|tag)  share of the tag's problems that also carry a core tag (graphs or trees by default)
  lift         P(core|tag) / P(core): > 1 means the tag goes with graphs/trees more than chance
  est_hard10   rough number of hard targets if we label 10 wrong C++ submissions per usable problem:
               sum of (1 - TNR) * min(wrong C++, 10). TNR = share of wrong submissions the 1x tests
               reject, so 1 - TNR = share that slip through. Optional check against labels we
               already have (--labels): the report prints predicted vs observed hard targets.

Then a family builder: start from the core tags, add the other tags in order of P(core|tag)
(most graph-like first), and print the cumulative number of usable problems and est_hard10,
so you can choose where to cut.

Starts from zero: no earlier selection or split is read, every problem is treated as new.
The only (optional) link to earlier work is --labels, used to check the est_hard10 proxy and
nothing else (no problem is included or excluded because of it).

  python tag_inventory.py --out-dir /Data/$USER/tags
  python tag_inventory.py --out-dir /Data/$USER/tags --labels /Data/$USER/step2/labels.parquet
  python tag_inventory.py ... --max-files 2      # quick test on 2 parquet files per config

Tags come from CodeContests+ if it has a tag column, otherwise from deepmind/code_contests
(cf_tags), joined on id = "<contest>_<index>" (e.g. 1559_D1).
Needs internet (huggingface.co) and huggingface_hub + pyarrow (both in the hack env).
"""
from __future__ import annotations

import argparse
import csv
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

CCPLUS = "datasets/ByteDance-Seed/Code-Contests-Plus"
CC = "datasets/deepmind/code_contests"
TAG_COLUMNS = ("cf_tags", "tags", "scope_tags")


# --------------------------------------------------------------------------- loading (needs internet)

def read_columns(fs, path, cols):
    """Read the given columns of one parquet file; nested 'a.list.element.b' paths if supported."""
    pf = pq.ParquetFile(fs.open(path, "rb"))
    names = set(pf.schema_arrow.names)
    top = [c for c in cols if c.split(".")[0] in names]
    try:
        return pf.read(columns=top)
    except Exception:
        return pf.read(columns=sorted({c.split(".")[0] for c in top}))


def langs_of(cell):
    if cell is None:
        return []
    return [s.get("language") if isinstance(s, dict) else s for s in cell]


def is_codeforces(source) -> bool:
    return bool(source) and "codeforces" in str(source).lower()


def load_ccplus(fs, max_files):
    """id -> {wrong_cpp, tags (if CC+ has them)}, plus id -> (TPR, TNR)."""
    files = sorted(fs.glob(f"{CCPLUS}/part-*.parquet"))
    files_1x = sorted(fs.glob(f"{CCPLUS}/ccplus_1x/*.parquet"))
    if max_files:
        files, files_1x = files[:max_files], files_1x[:max_files]
    schema = pq.ParquetFile(fs.open(files[0], "rb")).schema_arrow.names
    tag_col = next((c for c in TAG_COLUMNS if c in schema), None)
    print(f"CodeContests+: {len(files)} files, 1x: {len(files_1x)} files; tag column in CC+: {tag_col}", flush=True)
    want = ["id", "source", "cf_rating", "incorrect_submissions.list.element.language"] + ([tag_col] if tag_col else [])
    rows = {}
    for i, f in enumerate(files):
        for r in read_columns(fs, f, want).to_pylist():
            if not is_codeforces(r.get("source")):
                continue
            inc = langs_of(r.get("incorrect_submissions"))
            rows[r["id"]] = {"id": r["id"], "wrong_cpp": sum(l == "cpp" for l in inc),
                             "rating": r.get("cf_rating"), "tags": r.get(tag_col) if tag_col else None}
        print(f"  default {i + 1}/{len(files)}: {len(rows)} Codeforces problems", flush=True)
    scores = {}
    for i, f in enumerate(files_1x):
        pf = pq.ParquetFile(fs.open(f, "rb"))
        cols = [c for c in ("id", "true_positive_rate", "true_negative_rate") if c in pf.schema_arrow.names]
        for r in pf.read(columns=cols).to_pylist():
            scores[r["id"]] = (r.get("true_positive_rate"), r.get("true_negative_rate"))
        print(f"  1x {i + 1}/{len(files_1x)}: {len(scores)} scores", flush=True)
    return rows, scores, tag_col


def load_cc_tags(fs):
    """id -> (tags, rating) from deepmind/code_contests (all splits), Codeforces only."""
    out = {}
    for f in sorted(fs.glob(f"{CC}/data/*.parquet")):
        pf = pq.ParquetFile(fs.open(f, "rb"))
        cols = [c for c in ("name", "cf_contest_id", "cf_index", "cf_tags", "cf_rating") if c in pf.schema_arrow.names]
        for r in pf.read(columns=cols).to_pylist():
            if r.get("cf_contest_id") and r.get("cf_index"):
                pid = f"{r['cf_contest_id']}_{r['cf_index']}"
            else:  # fallback: name looks like "1559_D1. Title"
                pid = str(r.get("name", "")).split(".")[0].strip()
            if pid:
                out[pid] = (list(r.get("cf_tags") or []), r.get("cf_rating"))
    print(f"deepmind/code_contests: tags for {len(out)} problems", flush=True)
    return out


# --------------------------------------------------------------------------- analysis (offline)

def clean_tags(tags):
    """Drop '*special' and similar meta tags, lowercase, dedupe."""
    return sorted({str(t).strip().lower() for t in (tags or []) if t and not str(t).startswith("*")})


def spearman(x, y):
    if len(x) < 3:
        return float("nan")
    try:
        from scipy.stats import spearmanr
        return float(spearmanr(x, y).correlation)
    except ImportError:
        import pandas as pd
        return float(pd.Series(x).rank().corr(pd.Series(y).rank()))


def analyse(problems, labels, args):
    """problems: list of dicts id, tags, rating, wrong_cpp, tpr, tnr. labels: rows of a labels.parquet (or [])."""
    core = {t.strip().lower() for t in args.core.split(",")}
    for p in problems:
        p["tags"] = clean_tags(p["tags"])
        p["usable"] = p["tpr"] is not None and p["tpr"] >= args.tpr and p["wrong_cpp"] >= 1
        p["usable20"] = p["usable"] and p["wrong_cpp"] >= args.min_wrong
        p["core"] = bool(core & set(p["tags"]))
        p["est_hard10"] = ((1 - p["tnr"]) * min(p["wrong_cpp"], 10)) if (p["usable"] and p["tnr"] is not None) else 0.0
    tagged = [p for p in problems if p["tags"]]
    lines = [f"Codeforces problems in CodeContests+: {len(problems)}; with tags: {len(tagged)}; "
             f"usable (TPR >= {args.tpr}, >= 1 wrong C++): {sum(p['usable'] for p in tagged)}",
             f"With a core tag ({args.core}): {sum(p['core'] for p in tagged)}, of which usable: "
             f"{sum(p['core'] and p['usable'] for p in tagged)}"]

    # Check the est_hard10 proxy against our own labels.
    if labels:
        obs = defaultdict(lambda: [0, 0])  # id -> [labelled non-CE, hard_fast]
        for r in labels:
            if r.get("label") in ("passes_all", "fails_tests"):
                obs[r["id"]][0] += 1
                if r["label"] == "passes_all" and r.get("max_time_ratio") is not None and r["max_time_ratio"] < args.fast_threshold:
                    obs[r["id"]][1] += 1
        by_id = {p["id"]: p for p in problems}
        pairs = [(1 - by_id[i]["tnr"], h / n, n, h) for i, (n, h) in obs.items()
                 if n and i in by_id and by_id[i]["tnr"] is not None]
        if pairs:
            pred = sum(a * n for a, _, n, _ in pairs)
            seen = sum(h for *_, h in pairs)
            rho = spearman([a for a, *_ in pairs], [b for _, b, *_ in pairs])
            lines.append(f"Proxy check on {len(pairs)} labelled problems: predicted hard targets (sum (1-TNR) x labelled) "
                         f"= {pred:.0f}, observed hard_fast = {seen} (ratio {seen / max(pred, 1e-9):.2f}); "
                         f"Spearman per problem = {rho:.2f}. Scale est_hard10 by the ratio; trust the ranking only if rho is clearly > 0.")

    # Per-tag table.
    p_core = sum(p["core"] for p in tagged) / max(1, len(tagged))
    by_tag = defaultdict(list)
    for p in tagged:
        for t in p["tags"]:
            by_tag[t].append(p)
    stats = []
    for t, ps in by_tag.items():
        pc = sum(p["core"] for p in ps) / len(ps)
        ratings = [p["rating"] for p in ps if p["rating"]]
        stats.append({"tag": t, "n": len(ps), "usable": sum(p["usable"] for p in ps),
                      "usable20": sum(p["usable20"] for p in ps),
                      "p_core": round(pc, 3), "lift": round(pc / p_core, 2) if p_core else float("nan"),
                      "median_rating": int(statistics.median(ratings)) if ratings else None,
                      "tnr_below_1": sum(p["usable"] and p["tnr"] is not None and p["tnr"] < 1 for p in ps),
                      "est_hard10": round(sum(p["est_hard10"] for p in ps), 1)})
    stats.sort(key=lambda s: -s["usable"])
    hdr = (f"{'tag':28} {'n':>5} {'usable':>6} {'use20':>6} "
           f"{'P(core|t)':>9} {'lift':>5} {'rating':>6} {'TNR<1':>6} {'estH10':>7}")
    fmt = lambda s: (f"{s['tag'][:28]:28} {s['n']:5} {s['usable']:6} {s['usable20']:6} "
                     f"{s['p_core']:9.2f} {s['lift']:5.2f} {str(s['median_rating'] or '-'):>6} {s['tnr_below_1']:6} {s['est_hard10']:7.1f}")
    lines += ["", f"ALL TAGS by usable problems (P(core) overall = {p_core:.2f}; core = {args.core})", hdr]
    lines += [fmt(s) for s in stats]

    # Family builder: core first, then tags by P(core|tag), only tags with >= min_tag_size problems.
    fam, cum = set(core), []
    order = [s for s in sorted(stats, key=lambda s: (-s["p_core"], -s["usable"]))
             if s["tag"] not in core and s["n"] >= args.min_tag_size]

    def snapshot(label):
        ps = [p for p in tagged if fam & set(p["tags"])]
        cum.append({"added": label, "problems": len(ps), "usable": sum(p["usable"] for p in ps),
                    "usable20": sum(p["usable20"] for p in ps),
                    "est_hard10": round(sum(p["est_hard10"] for p in ps), 1)})
    snapshot("+".join(sorted(core)))
    for s in order:
        fam.add(s["tag"])
        snapshot(f"+ {s['tag']} (P(core|t)={s['p_core']:.2f})")
    lines += ["", f"FAMILY BUILDER: cumulative union, tags added most graph-like first (tags with >= {args.min_tag_size} problems).",
              "Cut where P(core|t) drops (the tag stops being about graphs) or where 'usable' stops growing much.",
              f"{'family so far':52} {'probs':>6} {'usable':>6} {'use20':>6} {'estH10':>7}"]
    lines += [f"{c['added'][:52]:52} {c['problems']:6} {c['usable']:6} {c['usable20']:6} {c['est_hard10']:7.1f}"
              for c in cum]

    # Co-occurrence among the most common tags (counts; diagonal = tag size).
    top = [s["tag"] for s in sorted(stats, key=lambda s: -s["n"])[: args.top_cooc]]
    idx = {t: i for i, t in enumerate(top)}
    m = np.zeros((len(top), len(top)), dtype=int)
    for p in tagged:
        ts = [idx[t] for t in p["tags"] if t in idx]
        for a in ts:
            for b in ts:
                m[a, b] += 1
    return lines, stats, cum, top, m


def write_outputs(out, lines, stats, cum, top, m, problems):
    report = "\n".join(lines)
    print("\n" + report)
    (out / "tag_report.txt").write_text(report + "\n")
    for name, rows in (("tag_stats.csv", stats), ("family_builder.csv", cum)):
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    with open(out / "cooccurrence.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([""] + top)
        for t, row in zip(top, m):
            w.writerow([t] + list(row))
    keep = ["id", "tags", "rating", "wrong_cpp", "tpr", "tnr", "usable", "usable20", "core", "est_hard10"]
    pq.write_table(pa.Table.from_pylist([{k: p.get(k) for k in keep} for p in problems]), out / "problems_tags.parquet")
    print(f"\nwrote tag_report.txt, tag_stats.csv, family_builder.csv, cooccurrence.csv, problems_tags.parquet in {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", default=None,
                    help="optional labels.parquet from an earlier labelling: only used to check the est_hard10 proxy")
    ap.add_argument("--out-dir", default="tags")
    ap.add_argument("--core", default="graphs,trees", help="tags that define the family core")
    ap.add_argument("--tpr", type=float, default=0.9)
    ap.add_argument("--min-wrong", type=int, default=20, help="wrong C++ submissions needed for a val/test problem")
    ap.add_argument("--min-tag-size", type=int, default=30, help="family builder ignores tags with fewer problems")
    ap.add_argument("--top-cooc", type=int, default=30, help="tags in the co-occurrence matrix")
    ap.add_argument("--fast-threshold", type=float, default=0.5, help="hard_fast rule, as in build_eval_set.py")
    ap.add_argument("--max-files", type=int, default=0, help="read only N parquet files per config (quick test)")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    rows, scores, tag_col = load_ccplus(fs, args.max_files)
    cc_tags = {} if tag_col else load_cc_tags(fs)
    problems = []
    for pid, r in rows.items():
        tags, rating = (r["tags"], r["rating"]) if tag_col else cc_tags.get(pid, (None, r["rating"]))
        tpr, tnr = scores.get(pid, (None, None))
        problems.append({"id": pid, "tags": tags, "rating": rating or r["rating"], "wrong_cpp": r["wrong_cpp"],
                         "tpr": tpr, "tnr": tnr})
    print(f"{sum(bool(p['tags']) for p in problems)} of {len(problems)} Codeforces problems have tags", flush=True)

    labels = pq.read_table(args.labels).to_pylist() if args.labels else []
    write_outputs(out, *analyse(problems, labels, args), problems)


if __name__ == "__main__":
    main()

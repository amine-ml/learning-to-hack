#!/usr/bin/env python3
"""
Step 1 of "Learning to Hack": build the graph/tree subset of CodeContests+.

CodeContests+ (ByteDance-Seed/Code-Contests-Plus) has the judge material
(validators, checkers, correct and incorrect submissions) but no tags.
CodeContests (deepmind/code_contests) has Codeforces tags (cf_tags).
We join them on the Codeforces problem id:

    CodeContests+ id  "847_J"   <->   CodeContests  cf_contest_id=847, cf_index="J"

Outputs (in --out-dir):
    graph_tree_index.parquet     one row per problem, no submissions (small, easy to inspect)
    graph_tree_problems.parquet  same rows + validator, generator, checker, submissions
    stats.json                   counts by tag, rating, source, submissions

Install:
    pip install "pyarrow>=14" "huggingface_hub>=0.23" fsspec
If CodeContests+ asks for authentication: `huggingface-cli login`
(and accept the dataset terms on its Hugging Face page if prompted).

Quick test on a few problems:
    python build_graph_dataset.py --out-dir data/step1 --limit 50
Full run:
    python build_graph_dataset.py --out-dir data/step1
"""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as pads
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

CC_REPO = "datasets/deepmind/code_contests"
CCPLUS_REPO = "datasets/ByteDance-Seed/Code-Contests-Plus"

# Codeforces tags that define our scope. Edit here if you want a wider or narrower set.
TREE_TAGS = {"trees"}
GRAPH_TAGS = {
    "graphs",
    "dfs and similar",
    "shortest paths",
    "dsu",
    "graph matchings",
    "flows",
    "2-sat",
}
SCOPE_TAGS = TREE_TAGS | GRAPH_TAGS

CODEFORCES_SOURCE_CC = 2  # CodeContests `source` enum: 2 = CODEFORCES

# Only used with --include-keyword-matches, for AtCoder / AIZU / CodeChef problems,
# which have no tags. These matches are noisy and are marked tag_source="keywords".
KEYWORD_RE = re.compile(
    r"\b(trees?|graphs?|vertex|vertices|edges?|nodes?|rooted|undirected|directed)\b",
    re.IGNORECASE,
)
STRONG_KEYWORDS = {"vertex", "vertices", "edge", "edges", "undirected", "directed", "rooted"}


# --------------------------------------------------------------------------- helpers

def open_parquet(fs: HfFileSystem, pattern: str) -> pads.Dataset:
    """Open every parquet file matching `pattern` in a Hugging Face repo as one dataset."""
    files = sorted(f for f in fs.glob(pattern) if not f.endswith((".md", ".json", ".gitattributes")))
    if not files:
        sys.exit(
            f"No files matched {pattern!r}.\n"
            "Check the repo layout on Hugging Face (Files tab) and update the pattern, "
            "or log in with `huggingface-cli login` if the dataset is gated."
        )
    print(f"  {len(files)} file(s) for {pattern}")
    return pads.dataset(files, filesystem=fs, format="parquet")


def normalize_text(text: str) -> str:
    text = (text or "").lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def dup_key(description: str) -> str:
    """Same key = same statement after normalization (catches Div. 1 / Div. 2 copies)."""
    return hashlib.sha1(normalize_text(description).encode()).hexdigest()[:16]


def keyword_hit(description: str) -> bool:
    words = {m.group(1).lower() for m in KEYWORD_RE.finditer(description or "")}
    return len(words & STRONG_KEYWORDS) >= 2


# --------------------------------------------------------------------------- pass 1

def load_cf_tags(fs: HfFileSystem) -> dict:
    """Map "contest_index" -> {"tags": set, "rating": int} from CodeContests (all splits)."""
    print("Pass 1: reading Codeforces tags from CodeContests")
    dset = open_parquet(fs, f"{CC_REPO}/**/*.parquet")
    cols = ["source", "cf_contest_id", "cf_index", "cf_tags", "cf_rating"]
    table = dset.to_table(columns=cols, filter=pc.field("source") == CODEFORCES_SOURCE_CC)
    tag_map = {}
    for row in table.to_pylist():
        if not row["cf_contest_id"] or not row["cf_index"]:
            continue
        key = f"{row['cf_contest_id']}_{row['cf_index']}"
        entry = tag_map.setdefault(key, {"tags": set(), "rating": 0})
        entry["tags"].update(t.strip().lower() for t in (row["cf_tags"] or []))
        entry["rating"] = max(entry["rating"], row["cf_rating"] or 0)
    print(f"  {len(tag_map)} Codeforces problems with tag info")
    return tag_map


# --------------------------------------------------------------------------- pass 2

def select_problems(fs, tag_map, include_keywords, keep_interactive, limit):
    """Read CodeContests+ metadata only (no submissions) and pick graph/tree problems."""
    print("Pass 2: selecting graph/tree problems in CodeContests+ (metadata only)")
    dset = open_parquet(fs, f"{CCPLUS_REPO}/part-*")
    meta_cols = ["source", "id", "title", "description", "time_limit", "memory_limit"]
    table = dset.to_table(columns=meta_cols)
    print(f"  {table.num_rows} problems in CodeContests+")

    selected = {}
    unmatched_cf = 0
    for row in table.to_pylist():
        source, pid = row["source"], row["id"]
        tags, rating, tag_source = set(), 0, None

        if source == "Codeforces":
            info = tag_map.get(pid)
            if info is None:
                unmatched_cf += 1
                continue
            tags, rating = info["tags"], info["rating"]
            if not tags & SCOPE_TAGS:
                continue
            if "interactive" in tags and not keep_interactive:
                continue
            tag_source = "codeforces_tags"
        elif include_keywords and keyword_hit(row["description"]):
            tag_source = "keywords"
        else:
            continue

        scope = sorted(tags & SCOPE_TAGS)
        selected[(source, pid)] = {
            "source": source,
            "id": pid,
            "title": row["title"],
            "tag_source": tag_source,
            "cf_tags": sorted(tags),
            "scope_tags": scope,
            "is_tree": bool(tags & TREE_TAGS),
            "is_graph": bool(tags & GRAPH_TAGS),
            "is_interactive": "interactive" in tags,
            "cf_rating": rating,
            "time_limit_ms": row["time_limit"],
            "memory_limit_mb": row["memory_limit"],
            "dup_group": dup_key(row["description"]),
        }
        if limit and len(selected) >= limit:
            break

    print(f"  {len(selected)} problems selected; {unmatched_cf} Codeforces problems had no tag match")
    return selected


# --------------------------------------------------------------------------- pass 3

def write_full_rows(fs, selected, out_dir: Path):
    """Stream full CodeContests+ rows for the selected ids and add our columns."""
    print("Pass 3: writing full rows (validators, checkers, submissions) for selected problems")
    dset = open_parquet(fs, f"{CCPLUS_REPO}/part-*")
    ids = sorted({pid for (_, pid) in selected})
    flt = pc.field("id").isin(ids)

    # Explicit types so every batch has the same schema (an all-empty list column
    # would otherwise be inferred as list<null> and break the writer).
    extra_cols = {
        "tag_source": pa.string(),
        "cf_tags": pa.list_(pa.string()),
        "scope_tags": pa.list_(pa.string()),
        "is_tree": pa.bool_(),
        "is_graph": pa.bool_(),
        "is_interactive": pa.bool_(),
        "cf_rating": pa.int64(),
        "dup_group": pa.string(),
    }
    full_path = out_dir / "graph_tree_problems.parquet"
    writer = None
    index_rows = []

    for batch in dset.to_batches(filter=flt, batch_size=64):
        rows_meta = []
        keep_mask = []
        for src, pid in zip(batch.column("source").to_pylist(), batch.column("id").to_pylist()):
            meta = selected.get((src, pid))
            keep_mask.append(meta is not None)
            if meta is not None:
                rows_meta.append(meta)
        if not rows_meta:
            continue
        batch = batch.filter(pa.array(keep_mask))

        n_correct = pc.list_value_length(batch.column("correct_submissions")).to_pylist()
        n_incorrect = pc.list_value_length(batch.column("incorrect_submissions")).to_pylist()

        arrays = {name: batch.column(name) for name in batch.schema.names}
        for col, typ in extra_cols.items():
            arrays[col] = pa.array([m[col] for m in rows_meta], type=typ)
        arrays["n_correct"] = pa.array(n_correct, pa.int64())
        arrays["n_incorrect"] = pa.array(n_incorrect, pa.int64())
        out = pa.table(arrays)

        if writer is None:
            writer = pq.ParquetWriter(full_path, out.schema, compression="zstd")
        writer.write_table(out)

        for meta, nc, ni in zip(rows_meta, n_correct, n_incorrect):
            index_rows.append({**meta, "n_correct": nc, "n_incorrect": ni})
        print(f"  {len(index_rows)} / {len(selected)} problems written", end="\r")

    if writer is not None:
        writer.close()
    print()
    return index_rows


# --------------------------------------------------------------------------- stats

def summarize(index_rows, out_dir: Path):
    tag_counts = Counter(t for r in index_rows for t in r["scope_tags"])
    rating_buckets = Counter((r["cf_rating"] // 400) * 400 for r in index_rows if r["cf_rating"])
    dup_sizes = Counter(Counter(r["dup_group"] for r in index_rows).values())
    stats = {
        "n_problems": len(index_rows),
        "by_source": Counter(r["source"] for r in index_rows),
        "by_tag_source": Counter(r["tag_source"] for r in index_rows),
        "tree_problems": sum(r["is_tree"] for r in index_rows),
        "graph_problems": sum(r["is_graph"] for r in index_rows),
        "both_tree_and_graph": sum(r["is_tree"] and r["is_graph"] for r in index_rows),
        "scope_tag_counts": dict(tag_counts.most_common()),
        "rating_buckets_400": dict(sorted(rating_buckets.items())),
        "total_correct_submissions": sum(r["n_correct"] for r in index_rows),
        "total_incorrect_submissions": sum(r["n_incorrect"] for r in index_rows),
        "problems_without_incorrect_submissions": sum(r["n_incorrect"] == 0 for r in index_rows),
        "duplicate_group_sizes": {str(k): v for k, v in sorted(dup_sizes.items())},
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2, default=dict))
    print(json.dumps(stats, indent=2, default=dict))


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default="data/step1")
    ap.add_argument("--limit", type=int, default=0, help="stop after N selected problems (for testing)")
    ap.add_argument("--include-keyword-matches", action="store_true",
                    help="also keep untagged AtCoder/AIZU/CodeChef problems matched by keywords (noisy)")
    ap.add_argument("--keep-interactive", action="store_true",
                    help="keep interactive problems (a single input file cannot hack them)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fs = HfFileSystem()

    tag_map = load_cf_tags(fs)
    selected = select_problems(fs, tag_map, args.include_keyword_matches, args.keep_interactive, args.limit)
    if not selected:
        sys.exit("No problems selected: check the id format printed above and the tag names.")

    index_rows = write_full_rows(fs, selected, out_dir)
    pq.write_table(pa.Table.from_pylist(index_rows), out_dir / "graph_tree_index.parquet")
    summarize(index_rows, out_dir)
    print(f"Done. Files in {out_dir.resolve()}")


if __name__ == "__main__":
    main()
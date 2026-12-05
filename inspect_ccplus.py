#!/usr/bin/env python3
"""
Inspect CodeContests+ before writing the labelling script.

Prints:
  1. the column names and types of the `default` subset and of the `1x` subset
     (schema only: reads file footers, downloads almost nothing);
  2. for ONE problem: its generator_cmd, the keys of a submission entry,
     and what the test-case column(s) of the `1x` subset look like.

Part 2 reads one row group of one `1x` file, which can be a few hundred MB.

Run:
    python inspect_ccplus.py > inspect_output.txt
and send inspect_output.txt.
"""

import json

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

REPO = "datasets/ByteDance-Seed/Code-Contests-Plus"


def short(value, n=600):
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    return text if len(text) <= n else text[:n] + f" ... [{len(text)} chars]"


def main():
    fs = HfFileSystem()

    print("=== Files ===")
    default_files = sorted(f for f in fs.glob(f"{REPO}/part-*"))
    x1_files = sorted(fs.glob(f"{REPO}/ccplus_1x/*.parquet"))
    print(f"default: {len(default_files)} files, e.g. {default_files[:2]}")
    print(f"1x     : {len(x1_files)} files, e.g. {x1_files[:2]}")

    print("\n=== Schema: default ===")
    with fs.open(default_files[0], "rb") as f:
        print(pq.read_schema(f))

    print("\n=== Schema: 1x ===")
    with fs.open(x1_files[0], "rb") as f:
        pf = pq.ParquetFile(f)
        print(pf.schema_arrow)
        print(f"\nrow groups in first 1x file: {pf.num_row_groups}, rows: {pf.metadata.num_rows}")

        default_cols = {"source", "id", "title", "description", "time_limit", "memory_limit",
                        "validator", "generator", "generator_cmd", "checker",
                        "correct_submissions", "incorrect_submissions"}
        extra_cols = [c for c in pf.schema_arrow.names if c not in default_cols]
        print(f"columns only in 1x: {extra_cols}")

        cols = ["source", "id", "generator_cmd", "correct_submissions"] + extra_cols
        cols = [c for c in cols if c in pf.schema_arrow.names]
        table = pf.read_row_group(0, columns=cols)
        row = table.slice(0, 1).to_pylist()[0]

    print("\n=== One problem from 1x ===")
    print("source / id:", row.get("source"), row.get("id"))
    print("\ngenerator_cmd:\n", short(row.get("generator_cmd")))
    subs = row.get("correct_submissions") or []
    if subs:
        print("\nkeys of one submission entry:", list(subs[0].keys()) if isinstance(subs[0], dict) else type(subs[0]))
        print("one submission entry (truncated):", short(subs[0], 300))
    for c in extra_cols:
        value = row.get(c)
        print(f"\ncolumn {c!r}: python type {type(value).__name__}")
        if isinstance(value, list):
            print(f"  length {len(value)}")
            if value:
                print("  first element (truncated):", short(value[0]))
        else:
            print("  value (truncated):", short(value))


if __name__ == "__main__":
    main()

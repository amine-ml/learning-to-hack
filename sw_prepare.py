#!/usr/bin/env python3
"""
sw_prepare.py - 2026-12-14. Turns Nour's StillWrong release (stillwrong.tar.gz, 14 Dec) into the two inputs our
evaluation already reads, so that run_e0.py and judge.py run on it UNCHANGED (same prompt v4, same judge, same rules):

  OUT/step1/graph_tree_problems.parquet   what judge.py reads (the file name is fixed in judge.py; the content is NOT
                                          graph/tree problems): id, title, time_limit (ms), memory_limit (MB),
                                          validator, checker, correct_submissions, generator, generator_cmd
  OUT/eval/test_targets.parquet           what run_e0.py reads: one row per target
  OUT/eval/test_problems.parquet          one row per problem (statement, limits, rating, the correct solution
                                          shown in the prompt)
  OUT/manifest.json                       counts, every target left out and why, md5 of the archive

Decisions (each can be changed with an option; say so in the paper if changed):
  - ALL 2,401 targets, both of Nour's halves (her train/test split is for training on StillWrong; we train on
    nothing here, so both halves are unseen by our models). Her half is kept as a column (sw_half).
    Problems that are also in OUR graph/tree data are flagged later by sw_info.py, not removed here: the
    pre-registered analysis decides what counts (removing them now would need a rebuild to undo).
  - category = "stillwrong" for every target (her targets pass every test; we have no time ratio for them, so
    our hard_fast / hard_slow split does not exist yet). run_e0.py is called with --categories stillwrong.
  - target_id = "<problem>#<n>" for target file w<n>.cpp, the same form as our sets; n is the position in
    CodeContests+'s incorrect_submissions (Nour's naming keeps dataset positions), so it is comparable to our
    sub_index and sw_info.py can find targets that are also in our own test sets.
  - Correct solutions given to the judge = Nour's verified ones only (her reference + those that agreed with it on
    every test; 3 to 5 per problem). judge.py picks 3 of them with its usual seeded shuffle and needs 2 to agree.
  - Solution shown in the prompt = the SHORTEST verified solution of at most --max-code-chars characters (rule of
    build_eval_set.py), not Nour's "reference" field: our prompt rule, applied to her data.
  - Targets longer than --max-code-chars (12,000) are left out, as in build_eval_set.py (7 of 2,401 on 14 Dec);
    listed in manifest.json.
  - Statement = statement.md without its first line "# <title>" (Nour wrote "# title" + CodeContests+'s
    description; run_e0.py adds its own title line).
  - cf_rating: Nour's rating, 0 when unrated (as our sets: integer column).

  python sw_prepare.py --src ~/sw/stillwrong.tar.gz --out ~/sw/data      # CPU, under a minute
  (--src can also be the extracted stillwrong/ folder)
Refuses to overwrite an existing OUT (frozen once made; delete it by hand only before any run has used it).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import tarfile
import tempfile
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def read(p: Path) -> str:
    return p.read_text(errors="replace")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="stillwrong.tar.gz or the extracted stillwrong/ folder")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-code-chars", type=int, default=12000)
    args = ap.parse_args()
    out = Path(args.out).expanduser()
    if out.exists() and any(out.iterdir()):
        sys.exit(f"STOP: {out} exists and is not empty (the converted set is frozen once made)")

    src = Path(args.src).expanduser()
    md5 = None
    tmp = None
    if src.is_file():
        md5 = hashlib.md5(src.read_bytes()).hexdigest()
        tmp = tempfile.TemporaryDirectory(prefix="sw_")
        with tarfile.open(src) as tf:
            for m in tf.getmembers():   # untrusted archive: refuse absolute paths, '..' and links
                if m.name.startswith("/") or ".." in Path(m.name).parts or m.issym() or m.islnk():
                    sys.exit(f"STOP: unsafe path in archive: {m.name}")
            try:
                tf.extractall(tmp.name, filter="data")   # Python >= 3.12: also refuses unsafe members
            except TypeError:
                tf.extractall(tmp.name)
        root = Path(tmp.name) / "stillwrong"
    else:
        root = src
    if not (root / "targets.csv").exists():
        sys.exit(f"STOP: no targets.csv in {root}")

    rows = list(csv.DictReader(open(root / "targets.csv")))
    by_pid = {}
    for r in rows:
        by_pid.setdefault(r["problem"], []).append(r)

    judge_rows, prob_rows, targets, dropped = [], [], [], []
    for pid in sorted(by_pid):
        d = root / "problems" / pid
        pj = json.loads(read(d / "problem.json"))
        verified = [(v, read(d / "reference" / f"{v}.cpp")) for v in pj["verified"]]
        short = [c for _, c in verified if len(c) <= args.max_code_chars]
        if len(verified) < 2 or not short:
            for r in by_pid[pid]:
                dropped.append({"target": f"{pid}/{r['submission']}", "why": "fewer than 2 verified solutions or none short enough"})
            continue
        statement = read(d / "statement.md")
        head = f"# {pj['title']}\n"
        if statement.startswith(head):
            statement = statement[len(head):].lstrip("\n")
        judge_rows.append({
            "id": pid, "title": pj["title"], "time_limit": int(pj["time_limit_ms"]),
            "memory_limit": int(pj["memory_limit_mb"]),
            "validator": read(d / "validator.cpp"), "checker": read(d / "checker.cpp"),
            "correct_submissions": [{"language": "cpp", "code": c} for _, c in verified],
            "generator": read(d / "generator.cpp"), "generator_cmd": read(d / "generator_cmd.txt"),
        })
        kept = 0
        for r in sorted(by_pid[pid], key=lambda r: int(r["submission"][1:])):
            code = read(d / "targets" / f"{r['submission']}.cpp")
            if len(code) > args.max_code_chars:
                dropped.append({"target": f"{pid}/{r['submission']}", "why": f"code longer than {args.max_code_chars} chars ({len(code)})"})
                continue
            n = int(r["submission"][1:])
            targets.append({"target_id": f"{pid}#{n}", "id": pid, "split": "test", "category": "stillwrong",
                            "sub_index": n, "max_time_ratio": None, "verdict": None, "code": code,
                            "sw_half": r["half"], "checker_type": r["checker_type"]})
            kept += 1
        if kept:
            prob_rows.append({
                "id": pid, "split": "test", "title": pj["title"], "description": statement,
                "time_limit_ms": int(pj["time_limit_ms"]), "memory_limit_mb": int(pj["memory_limit_mb"]),
                "cf_rating": int(pj["rating"]) if str(pj.get("rating") or "").isdigit() else 0,
                "scope_tags": None, "is_tree": None, "is_graph": None,
                "reference_code": min(short, key=len), "sw_reference": pj["reference"],
                "sw_half": pj["half"], "checker_type": pj["checker_type"], "n_stillwrong": kept,
            })

    (out / "step1").mkdir(parents=True, exist_ok=True)
    (out / "eval").mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(judge_rows), out / "step1" / "graph_tree_problems.parquet")
    pq.write_table(pa.Table.from_pylist(targets), out / "eval" / "test_targets.parquet")
    pq.write_table(pa.Table.from_pylist(prob_rows), out / "eval" / "test_problems.parquet")
    manifest = {
        "source": str(src), "source_md5": md5, "made_by": "sw_prepare.py 2026-12-14",
        "targets_in_release": len(rows), "problems_in_release": len(by_pid),
        "targets_kept": len(targets), "problems_kept": len(prob_rows),
        "targets_by_half": dict(Counter(t["sw_half"] for t in targets)),
        "targets_by_checker": dict(Counter(t["checker_type"] for t in targets)),
        "max_code_chars": args.max_code_chars, "left_out": dropped,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps({k: v for k, v in manifest.items() if k != "left_out"}, indent=1))
    print(f"left out: {len(dropped)} targets (see manifest.json)")
    print(f"wrote {out}/step1/graph_tree_problems.parquet, {out}/eval/test_targets.parquet, test_problems.parquet")


if __name__ == "__main__":
    main()

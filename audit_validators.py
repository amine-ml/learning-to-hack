#!/usr/bin/env python3
"""
Audit of the CodeContests+ validators with the official Codeforces tests from the original
DeepMind CodeContests dataset (deepmind/code_contests: public_tests = the statement samples,
private_tests = the hidden tests). These inputs were used by Codeforces itself, so they are valid
by definition: a validator that rejects one of them is wrong for that problem, and can also reject
correct model tests (found 2026-11-29: the cycle checks of 191_D, 231_E, 1219_B, 902_E and 1299_D
reject a plain triangle, which is 191_D's own first sample).

Two stages, both CPU only and read-only for the project data (safe while training; use nice):
  1. fetch (once, network): reads only the needed columns of deepmind/code_contests from the
     Hugging Face Hub and keeps the tests of our problems in <cache-dir>/cc_tests.parquet
  2. audit: runs each problem's validator on those tests; writes <out>/validator_audit.csv and .txt

  nice -n 10 python audit_validators.py --step2-dir /Data/$USER/step2 \
      --train-dir /Data/$USER/train_set --eval-dir /Data/$USER/eval --cache-dir /Data/$USER/cc_tests

Decisions and limits (Amine may change them):
- Matching: our id "191_D" = CodeContests cf_contest_id 191, cf_index "D" (also "1249_B1" -> "B1").
  Problems not found there are reported as "not_in_codecontests" (not audited).
- Tests used: all public tests + up to --max-private (default 30) private tests per problem, in
  dataset order. generated_tests are NOT used: DeepMind made them by mutating inputs, so they
  are not guaranteed valid.
- Inputs over --max-bytes (default 1,000,000, the judge's limit for model tests) are skipped,
  and so are inputs that look truncated (ending in "..." or "…": Codeforces shows long tests
  cut, and a cut test is not a valid input).
- Each input gets the judge's normalisation (CRLF -> LF, trailing whitespace removed, one final
  newline), exactly what a model test gets; nothing else is changed.
- Validator limits as in the judge: 10 s, 1 GB.
- A problem is "rejects_official" if its validator rejects at least one official test. The first
  message is kept, marked "rule" (a rule of the statement, e.g. "more than one cycle") or
  "format" (spaces, line ends, end of file): with official inputs both mean a wrong validator,
  "format" ones are usually whitespace strictness, "rule" ones a wrong check.
- Impact = number of hard_fast / hard_slow / easy targets of the problem in its split.
"""
import argparse
import csv
import re
import tempfile
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

import judge as J
import label_targets as lt

FORMAT = re.compile(r"EOLN|EOF|end of file|space|whitespace|Expected (integer|int|long|double|token)|"
                    r"doesn't correspond to pattern|wrong output format|line", re.I)
CC_REPO = "datasets/deepmind/code_contests"


def kind(msg: str) -> str:
    return "" if not msg else ("format" if FORMAT.search(msg) else "rule")


def key_of(pid: str):
    contest, _, index = pid.partition("_")
    return (int(contest), index) if contest.isdigit() and index else None


def fetch(wanted: set, out_path: Path):
    """Keep the public/private tests of the wanted problems (column projection: only these
    columns are downloaded, row group by row group)."""
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    files = sorted(fs.glob(f"{CC_REPO}/**/*.parquet"))
    if not files:
        raise SystemExit(f"no parquet files found in {CC_REPO}")
    keys = {key_of(p): p for p in wanted if key_of(p)}
    cols = ["cf_contest_id", "cf_index", "public_tests", "private_tests"]
    rows = []
    for k, path in enumerate(files, 1):
        with fs.open(path, "rb") as fh:
            pf = pq.ParquetFile(fh)
            for g in range(pf.num_row_groups):
                ids = pf.read_row_group(g, columns=["cf_contest_id", "cf_index"]).to_pylist()
                hit = [i for i, r in enumerate(ids) if (r["cf_contest_id"], r["cf_index"]) in keys]
                if not hit:
                    continue
                t = pf.read_row_group(g, columns=cols).take(pa.array(hit)).to_pylist()
                for r in t:
                    rows.append({"id": keys[(r["cf_contest_id"], r["cf_index"])],
                                 "public": (r["public_tests"] or {}).get("input") or [],
                                 "private": (r["private_tests"] or {}).get("input") or []})
        print(f"  {k}/{len(files)} files read, {len(rows)} of our problems found", flush=True)
    seen, uniq = set(), []
    for r in rows:  # a problem can appear in two files (Div. 1 / Div. 2 copies): keep the first
        if r["id"] not in seen:
            seen.add(r["id"]); uniq.append(r)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(uniq), out_path)
    print(f"saved {len(uniq)} problems' tests to {out_path}", flush=True)


def truncated(s: str) -> bool:
    t = s.rstrip()
    return t.endswith("...") or t.endswith("…")


def check(task):
    pid, validator_code, tests, max_bytes = task
    use, skipped = [], Counter()
    for kind_, s in tests:
        if truncated(s):
            skipped["truncated"] += 1
        elif len(s.encode()) > max_bytes:
            skipped["too_large"] += 1
        else:
            use.append((kind_, s))
    if not use:
        return pid, "no_usable_test", 0, 0, "", "", dict(skipped)
    with tempfile.TemporaryDirectory(prefix="vaudit_") as d:
        d = Path(d)
        ok, err = lt.compile_cached(validator_code or "", d / "validator")
        if not ok:
            return pid, "validator_compile_error", len(use), 0, err[-150:].replace("\n", " "), "", dict(skipped)
        bad, msg, where = 0, "", ""
        for k, (kind_, s) in enumerate(use):
            f = d / f"t{k}.txt"
            f.write_text(J.normalise(s))
            r = J.run_capture([d / "validator"], f, None, 10.0, 1024, d)
            if r["status"] != "OK":
                bad += 1
                if not msg:
                    msg, where = r["message"] or r["status"], kind_
    return pid, ("rejects_official" if bad else "ok"), len(use), bad, msg, where, dict(skipped)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step1-dir", default="data/step1")
    ap.add_argument("--step2-dir", required=True, help="for the compile cache and testlib.h (<step2>/cache)")
    ap.add_argument("--train-dir", required=True, help="folder with train_problems.parquet")
    ap.add_argument("--eval-dir", required=True, help="folder with val_problems.parquet and test_problems.parquet")
    ap.add_argument("--cache-dir", required=True, help="where cc_tests.parquet is kept (fetched once)")
    ap.add_argument("--refetch", action="store_true", help="download the CodeContests tests again")
    ap.add_argument("--max-private", type=int, default=30, help="private tests per problem (all public ones are used)")
    ap.add_argument("--max-bytes", type=int, default=1_000_000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=None, help="output folder (default: --step2-dir)")
    args = ap.parse_args()
    cache = (Path(args.step2_dir) / "cache").resolve()
    lt.CFG.update(cache=str(cache))
    out = Path(args.out or args.step2_dir)

    split, counts = {}, {}
    for name, f in (("train", Path(args.train_dir) / "train_problems.parquet"),
                    ("val", Path(args.eval_dir) / "val_problems.parquet"),
                    ("test", Path(args.eval_dir) / "test_problems.parquet")):
        for r in pq.read_table(f, columns=["id", "n_hard_fast", "n_hard_slow", "n_easy"]).to_pylist():
            split[r["id"]] = name
            counts[r["id"]] = (r["n_hard_fast"] or 0, r["n_hard_slow"] or 0, r["n_easy"] or 0)

    cc_path = Path(args.cache_dir) / "cc_tests.parquet"
    if args.refetch or not cc_path.exists():
        print(f"fetching official tests of {len(split)} problems from {CC_REPO} ...", flush=True)
        fetch(set(split), cc_path)
    cc = {r["id"]: r for r in pq.read_table(cc_path).to_pylist()}

    validators = {r["id"]: r["validator"] for r in
                  pq.read_table(Path(args.step1_dir) / "graph_tree_problems.parquet", columns=["id", "validator"]).to_pylist()}
    tasks, res = [], []
    for pid in split:
        if pid not in cc:
            res.append((pid, "not_in_codecontests", 0, 0, "", "", {}))
            continue
        tests = [("public", s) for s in cc[pid]["public"]] + [("private", s) for s in cc[pid]["private"][: args.max_private]]
        tasks.append((pid, validators.get(pid), tests, args.max_bytes))
    print(f"{len(split)} problems in train/val/test: {len(tasks)} found in CodeContests; "
          f"checking with {args.workers} workers ...", flush=True)
    with Pool(args.workers, initializer=lt.CFG.update, initargs=(dict(cache=str(cache)),)) as pool:
        for i, r in enumerate(pool.imap_unordered(check, tasks, chunksize=4), 1):
            res.append(r)
            if i % 200 == 0:
                print(f"  {i}/{len(tasks)}", flush=True)

    res.sort(key=lambda r: (split[r[0]], r[1] != "rejects_official", r[0]))
    with open(out / "validator_audit.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "split", "status", "kind", "tests_checked", "rejected", "first_rejected_is",
                    "skipped_truncated", "skipped_too_large", "hard_fast", "hard_slow", "easy", "message"])
        for pid, st, n, bad, msg, where, sk in res:
            w.writerow([pid, split[pid], st, kind(msg) if st == "rejects_official" else "", n, bad, where,
                        sk.get("truncated", 0), sk.get("too_large", 0), *counts[pid], msg])

    lines = []
    for sp in ("train", "val", "test"):
        R = [r for r in res if split[r[0]] == sp]
        c = Counter(r[1] for r in R)
        badR = [r for r in R if r[1] == "rejects_official"]
        hf, hfa = sum(counts[r[0]][0] for r in badR), sum(counts[r[0]][0] for r in R)
        ea, eaa = sum(counts[r[0]][2] for r in badR), sum(counts[r[0]][2] for r in R)
        lines.append(f"{sp}: {len(R)} problems: " + ", ".join(f"{k} {v}" for k, v in c.most_common())
                     + f" | targets on problems whose validator rejects an official test: hard_fast {hf}/{hfa},"
                       f" easy {ea}/{eaa} | rule {sum(kind(r[4]) == 'rule' for r in badR)},"
                       f" format {sum(kind(r[4]) == 'format' for r in badR)}")
    lines.append("\nproblems whose validator rejects an official test (split, id, kind, rejected/checked, "
                 "first rejected test, hard_fast, message):")
    for pid, st, n, bad, msg, where, sk in res:
        if st == "rejects_official":
            lines.append(f"  {split[pid]:5} {pid:10} {kind(msg):6} {bad:3}/{n:<3} {where:7} hard {counts[pid][0]:3}  {msg[:100]}")
    txt = "\n".join(lines)
    (out / "validator_audit.txt").write_text(txt + "\n")
    print(txt)
    print(f"\nwritten: {out / 'validator_audit.csv'}, {out / 'validator_audit.txt'}")


if __name__ == "__main__":
    main()

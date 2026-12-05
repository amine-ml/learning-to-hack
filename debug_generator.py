#!/usr/bin/env python3
"""
Diagnose why generator commands fail for one problem.

Recompiles the problem's generator (with testlib.h from label_targets' cache),
runs every line of generator_cmd WITHOUT the memory limit and with a long timeout,
and prints, per command: status, exit code, time, output size, and the end of stderr.

Run:
    python debug_generator.py 405_E --step1-dir data/step1 --cache /Data/$USER/step2/cache
Optional: --timeout 60  --show-ok (also print commands that succeed)
"""

import argparse
import shlex
import subprocess
import tempfile
import time
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("problem_id")
    ap.add_argument("--step1-dir", default="data/step1")
    ap.add_argument("--cache", required=True, help="the cache/ folder created by label_targets.py")
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--show-ok", action="store_true")
    args = ap.parse_args()

    table = pq.read_table(Path(args.step1_dir) / "graph_tree_problems.parquet",
                          columns=["id", "generator", "generator_cmd", "validator"],
                          filters=[("id", "==", args.problem_id)])
    if table.num_rows == 0:
        raise SystemExit(f"{args.problem_id} not found")
    row = table.to_pylist()[0]

    work = Path(tempfile.mkdtemp(prefix=f"dbg_{args.problem_id}_"))
    for name in ("generator", "validator"):
        (work / f"{name}.cpp").write_text(row[name])
        proc = subprocess.run(["g++", "-O2", "-std=gnu++17", "-w", "-I", args.cache,
                               str(work / f"{name}.cpp"), "-o", str(work / name)],
                              capture_output=True, text=True)
        if proc.returncode != 0:
            raise SystemExit(f"{name} does not compile:\n{proc.stderr[-1500:]}")
    print(f"Compiled in {work}\n")

    lines = [ln.strip() for ln in row["generator_cmd"].splitlines() if ln.strip()]
    summary = Counter()
    for i, line in enumerate(lines):
        parts = shlex.split(line)
        out = work / f"t{i:03d}.in"
        start = time.monotonic()
        try:
            with open(out, "wb") as f:
                proc = subprocess.run([str(work / "generator"), *parts[1:]], stdout=f,
                                      stderr=subprocess.PIPE, timeout=args.timeout, cwd=work)
            elapsed = time.monotonic() - start
            status = "OK" if proc.returncode == 0 and out.stat().st_size > 0 else (
                "EMPTY" if proc.returncode == 0 else f"EXIT {proc.returncode}")
            err = proc.stderr.decode(errors="replace").strip().splitlines()[-1:] or [""]
        except subprocess.TimeoutExpired:
            elapsed, status, err = time.monotonic() - start, f"TIMEOUT>{args.timeout:.0f}s", [""]

        valid = ""
        if status == "OK":
            v = subprocess.run([str(work / "validator")], stdin=open(out, "rb"),
                               capture_output=True, text=True, timeout=60)
            valid = "valid" if v.returncode == 0 else "INVALID: " + (v.stderr.strip().splitlines()[-1:] or [""])[0][:80]
        summary[status if status != "OK" else f"OK ({'valid' if valid == 'valid' else 'invalid'})"] += 1

        if status != "OK" or args.show_ok:
            size = out.stat().st_size if out.exists() else 0
            print(f"[{i:03d}] {status:<14} {elapsed:6.2f}s {size / 1e6:8.2f} MB  {line[:70]}")
            if err[0]:
                print(f"       stderr: {err[0][:150]}")
            if valid:
                print(f"       {valid}")

    print("\nSummary:", dict(summary))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Step 2b of "Learning to Hack": label wrong submissions as easy or hard targets.

For each kept graph/tree problem (keep=True in test_quality.parquet):
  1. Regenerate the tests: compile the CodeContests+ generator with testlib.h,
     run each line of generator_cmd, keep inputs the validator accepts.
  2. Expected outputs: run correct C++ submissions (accepted on Codeforces);
     a test is kept only when two of them agree according to the checker.
     Tests where no two agree are dropped and logged in disagreements.jsonl.
  3. Run a sample of wrong C++ submissions (rejected on Codeforces) on the
     kept tests, smallest inputs first, stopping at the first failure.
  4. Label each one:
       fails_tests   (caught by the regenerated tests; verdict WA / RE / TLE)
       passes_all    (hard target: real bug, missed by every test)
       compile_error (excluded)

Outputs in --out-dir:
  results/<id>.json        one file per problem (lets the script resume)
  tests/<id>/NNN.in.gz     kept tests and expected answers (with --save-tests)
  disagreements.jsonl      tests where correct solutions disagreed
  labels.parquet           one row per labelled submission (all problems)
  summary.json             counts per split and label

Setup (once):
  - g++ with C++17 (g++ 11 is fine)
  - testlib.h is downloaded from GitHub on first run (or pass --testlib PATH)

Calibrate on a few problems first, then run test and val, then train:
  python label_targets.py --step1-dir /Data/$USER/step1 --out-dir /Data/$USER/step2 --limit 10
  python label_targets.py --step1-dir /Data/$USER/step1 --out-dir /Data/$USER/step2 --splits test,val
  python label_targets.py --step1-dir /Data/$USER/step1 --out-dir /Data/$USER/step2 --splits train --n-wrong 10
Run it inside tmux or with nohup: it takes hours. Re-running skips finished problems.

Safety: this compiles and runs code written by strangers (Codeforces submissions).
Each run gets CPU, memory, file-size limits and its own temporary folder, but it is
not a real sandbox. Run it as your normal user, never as root.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import random
import resource
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections import Counter
from multiprocessing import get_context
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

TESTLIB_URL = "https://raw.githubusercontent.com/MikeMirzayanov/testlib/master/testlib.h"
CXX_FLAGS = ["-O2", "-std=gnu++17", "-pipe", "-w"]
CXX_FALLBACK_FLAGS = ["-O2", "-std=gnu++20", "-pipe", "-w"]

CFG = {}  # filled in each worker by init_worker


# --------------------------------------------------------------------------- setup

def prepare_cache(cache: Path, testlib_arg: str | None) -> Path:
    """testlib.h + precompiled headers (bits/stdc++.h, testlib.h) to speed up compiling."""
    cache.mkdir(parents=True, exist_ok=True)
    testlib = cache / "testlib.h"
    if not testlib.exists():
        if testlib_arg:
            shutil.copy(testlib_arg, testlib)
        else:
            print(f"Downloading testlib.h from {TESTLIB_URL}")
            urllib.request.urlretrieve(TESTLIB_URL, testlib)

    # Precompiled headers: GCC uses dir/name.gch when it finds it in an include dir.
    # If a PCH does not match the flags, GCC silently ignores it (slower, still correct).
    bits_dir = cache / "bits"
    bits_dir.mkdir(exist_ok=True)
    stdcpp_gch = bits_dir / "stdc++.h.gch"
    if not stdcpp_gch.exists():
        probe = subprocess.run(
            ["g++", *CXX_FLAGS, "-x", "c++", "-E", "-H", "-"],
            input="#include <bits/stdc++.h>\n", capture_output=True, text=True,
        )
        header = next((ln[2:].strip() for ln in probe.stderr.splitlines() if ln.startswith(". ")), None)
        if header:
            print("Precompiling bits/stdc++.h ...")
            subprocess.run(["g++", *CXX_FLAGS, "-x", "c++-header", header, "-o", str(stdcpp_gch)])
    testlib_gch = cache / "testlib.h.gch"
    if not testlib_gch.exists():
        print("Precompiling testlib.h ...")
        subprocess.run(["g++", *CXX_FLAGS, "-x", "c++-header", str(testlib), "-o", str(testlib_gch)])
    return cache


def init_worker(cfg: dict):
    CFG.update(cfg)
    # Stop workers from being killed by Ctrl-C mid-write; the parent handles it.
    signal.signal(signal.SIGINT, signal.SIG_IGN)


# --------------------------------------------------------------------------- running programs

def compile_cached(code: str, exe: Path) -> tuple[bool, str]:
    """Compile judge programs once: many problems share the same checker (615 distinct
    in CodeContests+), and Div. 1/Div. 2 copies share generators and validators."""
    key = hashlib.sha1((code + " ".join(CXX_FLAGS)).encode()).hexdigest()
    cached = Path(CFG["cache"]) / "bin" / key
    if cached.exists():
        shutil.copy(cached, exe)
        return True, ""
    ok, err = compile_cpp(code, exe)
    if ok:
        cached.parent.mkdir(exist_ok=True)
        tmp = cached.with_suffix(f".{os.getpid()}.tmp")
        shutil.copy(exe, tmp)
        tmp.replace(cached)  # atomic, safe with parallel workers
    return ok, err


def compile_cpp(code: str, exe: Path, timeout: int = 60) -> tuple[bool, str]:
    src = exe.with_suffix(".cpp")
    src.write_text(code, errors="replace")
    last_err = ""
    for flags in (CXX_FLAGS, CXX_FALLBACK_FLAGS):
        cmd = ["g++", *flags, "-I", CFG["cache"], str(src), "-o", str(exe)]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return False, "compile timeout"
        if proc.returncode == 0:
            return True, ""
        last_err = proc.stderr[-2000:]
    return False, last_err


def _limits(mem_bytes: int, cpu_seconds: int, fsize_bytes: int):
    def apply():
        os.setsid()  # own process group, so a timeout kills everything it spawned
        resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
        try:  # Codeforces gives the stack the whole memory limit
            resource.setrlimit(resource.RLIMIT_STACK, (mem_bytes, mem_bytes))
        except (ValueError, OSError):
            pass
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 1))
        resource.setrlimit(resource.RLIMIT_FSIZE, (fsize_bytes, fsize_bytes))
    return apply


def run(args, stdin_path, stdout_path, time_limit_s: float, mem_mb: int, cwd) -> dict:
    """Run a program; return {"status": OK|TLE|RE, "time": seconds, "rc": int}."""
    mem_bytes = (mem_mb + 64) * 1024 * 1024  # slack for the C++ runtime and libraries
    wall = time_limit_s
    with open(stdin_path, "rb") if stdin_path else open(os.devnull, "rb") as fin, \
            open(stdout_path, "wb") if stdout_path else open(os.devnull, "wb") as fout:
        start = time.monotonic()
        proc = subprocess.Popen(
            [str(a) for a in args], stdin=fin, stdout=fout, stderr=subprocess.DEVNULL, cwd=cwd,
            preexec_fn=_limits(mem_bytes, int(wall) + 1, 512 * 1024 * 1024),
        )
        try:
            rc = proc.wait(timeout=wall)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            return {"status": "TLE", "time": round(time.monotonic() - start, 3), "rc": None}
        elapsed = time.monotonic() - start
    if rc == -signal.SIGXCPU:
        return {"status": "TLE", "time": round(elapsed, 3), "rc": rc}
    status = "OK" if rc == 0 else "RE"
    return {"status": status, "time": round(elapsed, 3), "rc": rc}


def check(checker: Path, inp: Path, out: Path, ans: Path, cwd) -> str:
    """testlib checker: exit 0 = OK, 1 = WA, 2 = presentation error, other = checker failure."""
    try:
        proc = subprocess.run([str(checker), str(inp), str(out), str(ans)],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                              cwd=cwd, timeout=CFG["checker_timeout"])
    except subprocess.TimeoutExpired:
        return "CHECKER_ERROR"
    return {0: "OK", 1: "WA", 2: "WA"}.get(proc.returncode, "CHECKER_ERROR")


# --------------------------------------------------------------------------- one problem

def load_problem(pid: str) -> dict:
    table = pq.read_table(CFG["problems_path"], filters=[("id", "==", pid)])
    return table.slice(0, 1).to_pylist()[0]


def generate_tests(row, gen_exe, val_exe, work: Path, stats: Counter) -> list[Path]:
    tests, seen = [], set()
    lines = [ln.strip() for ln in (row["generator_cmd"] or "").splitlines() if ln.strip()]
    # generator_cmd often has a "# description" line before each command: skip those.
    stats["comment_lines"] += sum(ln.startswith("#") for ln in lines)
    lines = [ln for ln in lines if not ln.startswith("#")]
    for i, line in enumerate(lines):
        try:
            parts = shlex.split(line)
        except ValueError:
            stats["gen_bad_command"] += 1
            continue
        inp = work / f"gen_{i:04d}.in"
        res = run([gen_exe, *parts[1:]], None, inp, CFG["gen_timeout"], 1024, work)
        if res["status"] != "OK" or inp.stat().st_size == 0:
            stats["gen_failed"] += 1
            continue
        if run([val_exe], inp, None, CFG["gen_timeout"], 1024, work)["status"] != "OK":
            stats["validator_rejected"] += 1
            continue
        digest = hashlib.sha1(inp.read_bytes()).hexdigest()
        if digest in seen:
            stats["duplicate_input"] += 1
            continue
        seen.add(digest)
        tests.append(inp)
    tests.sort(key=lambda p: p.stat().st_size)  # small tests first: most bugs show up early
    if CFG["max_tests"]:
        tests = tests[: CFG["max_tests"]]
    return tests


def expected_outputs(tests, refs, checker, row, work: Path, stats: Counter, pid: str):
    """Keep a test only when two correct solutions agree (per the checker)."""
    tl = row["time_limit"] / 1000 * CFG["time_margin"]
    kept = []
    for t_i, inp in enumerate(tests):
        outs, answer = [], None
        for r_i, ref in enumerate(refs):
            out = work / f"ref{r_i}_{t_i:04d}.out"
            if run([ref], inp, out, tl, row["memory_limit"], work)["status"] != "OK":
                continue
            for prev in outs:
                if check(checker, inp, out, prev, work) == "OK":
                    answer = prev
                    break
            if answer:
                break
            outs.append(out)
        if answer:
            kept.append((inp, answer))
        else:
            reason = "refs_disagree" if len(outs) >= 2 else "refs_failed"
            stats[reason] += 1
            if reason == "refs_disagree":
                log = {"id": pid, "test": inp.name, "input_bytes": inp.stat().st_size,
                       "outputs_head": [o.read_text(errors="replace")[:200] for o in outs]}
                with open(CFG["disagree_path"], "a") as f:
                    f.write(json.dumps(log) + "\n")
    return kept


def judge_submission(exe, kept, checker, row, work: Path) -> dict:
    """max_time_ratio = slowest test run time / the problem's time limit (without margin).
    A passes_all target near 1.0 was probably rejected on Codeforces for being too slow,
    not for a wrong answer: it needs a bigger test, not a logic counterexample."""
    limit = row["time_limit"] / 1000
    tl = limit * CFG["time_margin"]
    max_time = 0.0

    def verdict(label, v, t_i, t):
        return {"label": label, "verdict": v, "failing_test": t_i, "time": t,
                "max_time_ratio": round(max(max_time, t or 0) / limit, 3)}

    for t_i, (inp, ans) in enumerate(kept):
        out = work / "sub.out"
        res = run([exe], inp, out, tl, row["memory_limit"], work)
        if res["status"] == "TLE":  # rerun once: machine load can cause false timeouts
            res = run([exe], inp, out, tl, row["memory_limit"], work)
        if res["status"] in ("TLE", "RE"):
            return verdict("fails_tests", res["status"], t_i, res["time"])
        max_time = max(max_time, res["time"])
        check_result = check(checker, inp, out, ans, work)
        if check_result == "WA":
            return verdict("fails_tests", "WA", t_i, res["time"])
        if check_result == "CHECKER_ERROR":
            return verdict("judge_error", "CHECKER_ERROR", t_i, res["time"])
    return verdict("passes_all", "OK", None, None)


def process_problem(task) -> dict:
    pid, split = task
    started = time.monotonic()
    out_path = Path(CFG["out_dir"]) / "results" / f"{pid}.json"
    result = {"id": pid, "split": split, "status": "ok", "stats": {}, "targets": []}
    stats = Counter()
    work = Path(tempfile.mkdtemp(prefix=f"lt_{pid}_", dir=CFG["tmp_root"]))
    try:
        row = load_problem(pid)
        result["time_limit_ms"], result["memory_limit_mb"] = row["time_limit"], row["memory_limit"]

        # Judge programs.
        exes = {}
        for name in ("generator", "validator", "checker"):
            ok, err = compile_cached(row[name] or "", work / name)
            if not ok:
                result.update(status=f"{name}_compile_error", error=err[-500:])
                return finish(result, stats, started, out_path)
            exes[name] = work / name

        tests = generate_tests(row, exes["generator"], exes["validator"], work, stats)
        stats["tests_valid"] = len(tests)
        if not tests:
            result["status"] = "no_valid_tests"
            return finish(result, stats, started, out_path)

        # Reference solutions: correct C++ submissions, in random order.
        rng = random.Random(f"{CFG['seed']}-{pid}")
        correct = [s["code"] for s in row["correct_submissions"] if s["language"] == "cpp"]
        rng.shuffle(correct)
        refs = []
        for i, code in enumerate(correct[: CFG["n_correct"] * 3]):
            ok, _ = compile_cpp(code, work / f"ref{len(refs)}")
            if ok:
                refs.append(work / f"ref{len(refs)}")
            if len(refs) == CFG["n_correct"]:
                break
        if len(refs) < 2:
            result["status"] = "not_enough_references"
            return finish(result, stats, started, out_path)

        kept = expected_outputs(tests, refs, exes["checker"], row, work, stats, pid)
        stats["tests_kept"] = len(kept)
        if not kept:
            result["status"] = "no_kept_tests"
            return finish(result, stats, started, out_path)
        if CFG["save_tests"]:
            save_tests(pid, kept)

        # Wrong submissions: sample C++ ones, keep their index in the original list.
        sample = sample_wrong(row, pid, rng, stats)
        for sub_index, code in sample:
            exe = work / "sub"
            ok, _ = compile_cpp(code, exe)
            if not ok:
                verdict = {"label": "compile_error", "verdict": "CE", "failing_test": None, "time": None,
                           "max_time_ratio": None}
            else:
                verdict = judge_submission(exe, kept, exes["checker"], row, work)
            result["targets"].append({"sub_index": sub_index, **verdict})
        return finish(result, stats, started, out_path)
    except Exception as e:  # keep going on other problems; the error is recorded
        result.update(status="script_error", error=repr(e)[-500:])
        return finish(result, stats, started, out_path)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def sample_wrong(row, pid, rng, stats):
    """Sample up to n_wrong wrong C++ submissions as (sub_index, code).
    Default: from rng (seeded with --seed and the problem id), exactly as in the first labelling.
    With --exclude-labels (2026-12-09, test set v2): submissions already labelled in that labels.parquet
    are removed first and the sample uses its own generator, seeded with --wrong-seed and the problem id,
    so the new targets share no submission with the old set (the reference solutions stay the same)."""
    excluded = CFG.get("exclude", {}).get(pid, set())
    wrong = [(i, s["code"]) for i, s in enumerate(row["incorrect_submissions"])
             if s["language"] == "cpp" and i not in excluded]
    stats["wrong_cpp_available"] = len(wrong)
    stats["wrong_cpp_excluded"] = len(excluded)
    if CFG.get("wrong_seed") is not None:
        rng = random.Random(f"{CFG['wrong_seed']}-{pid}-wrong")
    return rng.sample(wrong, min(CFG["n_wrong"], len(wrong)))


def save_tests(pid: str, kept):
    folder = Path(CFG["out_dir"]) / "tests" / pid
    folder.mkdir(parents=True, exist_ok=True)
    for i, (inp, ans) in enumerate(kept):
        for src, suffix in ((inp, "in"), (ans, "ans")):
            with open(src, "rb") as f_in, gzip.open(folder / f"{i:03d}.{suffix}.gz", "wb") as f_out:
                shutil.copyfileobj(f_in, f_out)


def finish(result, stats, started, out_path: Path) -> dict:
    result["stats"] = dict(stats)
    result["seconds"] = round(time.monotonic() - started, 1)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result))
    tmp.replace(out_path)  # atomic: a crash never leaves a half-written result
    return result


# --------------------------------------------------------------------------- summary

def summarize(out_dir: Path):
    rows, problems = [], []
    for path in sorted((out_dir / "results").glob("*.json")):
        res = json.loads(path.read_text())
        problems.append(res)
        for t in res["targets"]:
            rows.append({"id": res["id"], "split": res["split"], **t})
    if rows:
        pq.write_table(pa.Table.from_pylist(rows), out_dir / "labels.parquet")
    summary = {"problems": len(problems), "problem_status": dict(Counter(p["status"] for p in problems))}
    test_stats = Counter()
    for p in problems:
        test_stats.update(p.get("stats", {}))
    summary["test_generation_totals"] = {k: v for k, v in test_stats.items() if k != "wrong_cpp_available"}
    for split in sorted({p["split"] for p in problems}):
        part = [r for r in rows if r["split"] == split]
        hard = [r for r in part if r["label"] == "passes_all"]
        ratios = [r.get("max_time_ratio") for r in hard if r.get("max_time_ratio") is not None]
        summary[split] = {
            "problems_ok": sum(p["split"] == split and p["status"] == "ok" for p in problems),
            "labels": dict(Counter(r["label"] for r in part)),
            "verdicts_of_fails": dict(Counter(r["verdict"] for r in part if r["label"] == "fails_tests")),
            "problems_with_hard_targets": len({r["id"] for r in hard}),
            "hard_targets_near_time_limit": sum(x >= 0.5 for x in ratios),
            "hard_targets_fast": sum(x < 0.5 for x in ratios),
            "hard_targets_without_timing": len(hard) - len(ratios),
        }
    secs = [p["seconds"] for p in problems]
    summary["seconds_per_problem_median"] = sorted(secs)[len(secs) // 2] if secs else None
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step1-dir", default="data/step1")
    ap.add_argument("--out-dir", default="data/step2")
    ap.add_argument("--splits", default="test,val", help="comma list among train,val,test")
    ap.add_argument("--limit", type=int, default=0, help="process at most N problems (calibration)")
    ap.add_argument("--n-wrong", type=int, default=20, help="wrong C++ submissions sampled per problem")
    ap.add_argument("--n-correct", type=int, default=3, help="correct solutions used as references (>= 2)")
    ap.add_argument("--max-tests", type=int, default=0, help="cap on tests per problem (0 = all)")
    ap.add_argument("--workers", type=int, default=8, help="parallel jobs; keep <= physical cores")
    ap.add_argument("--time-margin", type=float, default=1.5, help="multiplier on the time limit")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--testlib", default=None, help="path to testlib.h (else downloaded)")
    ap.add_argument("--tmp-root", default=None, help="where temporary folders go (default: <out-dir>/tmp)")
    ap.add_argument("--no-save-tests", action="store_true")
    ap.add_argument("--summarize-only", action="store_true")
    ap.add_argument("--exclude-labels", default=None,
                    help="labels.parquet of an earlier labelling: its (problem, sub_index) pairs are never sampled")
    ap.add_argument("--wrong-seed", type=int, default=None,
                    help="separate seed for sampling wrong submissions (needed with --exclude-labels)")
    args = ap.parse_args()

    step1, out_dir = Path(args.step1_dir), Path(args.out_dir)
    (out_dir / "results").mkdir(parents=True, exist_ok=True)
    if args.summarize_only:
        return summarize(out_dir)

    quality = pq.read_table(step1 / "test_quality.parquet").to_pylist()
    wanted = [s.strip() for s in args.splits.split(",") if s.strip()]
    order = {"test": 0, "val": 1, "train": 2}
    tasks = sorted(((q["id"], q["split"]) for q in quality if q["keep"] and q["split"] in wanted),
                   key=lambda t: (order.get(t[1], 9), t[0]))
    done = {p.stem for p in (out_dir / "results").glob("*.json")}
    tasks = [t for t in tasks if t[0] not in done]
    if args.limit:
        tasks = tasks[: args.limit]
    print(f"{len(done)} problems already done; {len(tasks)} to process with {args.workers} workers")
    if not tasks:
        return summarize(out_dir)

    cache = prepare_cache(out_dir / "cache", args.testlib)
    tmp_root = Path(args.tmp_root or out_dir / "tmp")
    tmp_root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "cache": str(cache.resolve()), "out_dir": str(out_dir), "tmp_root": str(tmp_root),
        "problems_path": str(step1 / "graph_tree_problems.parquet"),
        "disagree_path": str(out_dir / "disagreements.jsonl"),
        "n_wrong": args.n_wrong, "n_correct": max(2, args.n_correct), "max_tests": args.max_tests,
        "time_margin": args.time_margin, "seed": args.seed, "save_tests": not args.no_save_tests,
        "gen_timeout": 10.0, "checker_timeout": 10.0,
        "wrong_seed": args.wrong_seed, "exclude": {},
    }
    if args.exclude_labels:
        if args.wrong_seed is None:
            sys.exit("--exclude-labels needs --wrong-seed (a seed different from the first labelling)")
        old = pq.read_table(args.exclude_labels, columns=["id", "sub_index"]).to_pylist()
        for r in old:
            cfg["exclude"].setdefault(r["id"], set()).add(r["sub_index"])
        print(f"excluding {len(old)} submissions already labelled in {args.exclude_labels} "
              f"({len(cfg['exclude'])} problems)")

    started = time.monotonic()
    ctx = get_context("spawn")
    with ctx.Pool(args.workers, initializer=init_worker, initargs=(cfg,)) as pool:
        try:
            for n, res in enumerate(pool.imap_unordered(process_problem, tasks), 1):
                elapsed = time.monotonic() - started
                eta = elapsed / n * (len(tasks) - n)
                labels = Counter(t["label"] for t in res["targets"])
                print(f"[{n}/{len(tasks)}] {res['id']:>10} {res['split']:<5} {res['status']:<22} "
                      f"{res['seconds']:6.1f}s  {dict(labels)}  ETA {int(eta // 3600)}h{int(eta % 3600 // 60):02d}m",
                      flush=True)
        except KeyboardInterrupt:
            pool.terminate()
            print("\nInterrupted. Finished problems are saved; re-run the same command to resume.")
            sys.exit(1)
    summarize(out_dir)


if __name__ == "__main__":
    main()

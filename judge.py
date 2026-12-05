#!/usr/bin/env python3
"""
Step 3b of "Learning to Hack": the judge for model-generated tests.

Given (problem, input text written by the model, wrong submission), returns one of:
  invalid_input       empty, too large, or rejected by the problem's validator
  no_reference_answer valid input, but no two reference solutions agree on it
                      (they crash, time out or disagree): we cannot say what is correct
  not_hacked          the wrong submission gives an accepted answer
  hacked              the wrong submission fails: WA, RE or TLE (see "how"), and fails
                      again on each of --confirm_runs re-runs (default 2)
  flaky_hack          it failed once but passed a re-run: undefined behaviour in the
                      submission (e.g. random crashes). Counts as NOT hacked.
  judge_error         a judge program does not compile, or the checker crashes

The model can also write a Python generator instead of the input (judge_generator):
the generator runs with python -I, 10 s and 1 GB limits, in its own temporary folder;
what it prints is then judged as above (up to 64 MB). Extra result:
  generator_error     the generator crashes, times out, prints nothing or prints too much

It reuses label_targets.py (same compiler flags, limits, checker convention, the same
reference solutions picked with the same seed), so a test counts as a hack here exactly
when it would have counted as a failing test during labelling. This is both the
measuring tool for evaluation and the reward function for training.

The input is normalised before judging: CRLF -> LF, trailing whitespace removed,
one final newline added (testlib validators usually require it).

Use from Python:
    from judge import Judge
    j = Judge(step1_dir="data/step1", cache="/Data/$USER/step2/cache")
    j.judge("1_A", input_text, wrong_code)  # -> {"result": "hacked", "how": "WA", ...}

Or in parallel (one Judge per worker): judge_many(tasks, workers=8, **judge_kwargs)

Command line:
  # sanity check against the tests label_targets.py saved: the failing test of each
  # fails_tests target must hack it, and no saved test may hack a passes_all target
  python judge.py selfcheck --step1-dir data/step1 --step2-dir /Data/$USER/step2 --split test --n 60

  # judge one input by hand
  python judge.py one --step1-dir data/step1 --step2-dir /Data/$USER/step2 \
      --problem 1_A --input my_test.txt --sub-index 17
  # or with a generator written in Python
  python judge.py one ... --problem 1_A --generator my_gen.py --sub-index 17

Safety: like label_targets.py, this runs code written by strangers with resource
limits but no real sandbox. Run as your normal user, never as root.
"""

from __future__ import annotations

import argparse
import atexit
import gzip
import hashlib
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections import Counter, OrderedDict
from multiprocessing import get_context
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import label_targets as lt  # noqa: E402

JUDGE_COLS = ["id", "time_limit", "memory_limit", "validator", "checker", "correct_submissions"]


def run_capture(args, stdin_path, stdout_path, time_limit_s, mem_mb, cwd) -> dict:
    """Like label_targets.run, but also returns the last line of stderr ("message"):
    testlib validators print why they reject an input, Python prints its error."""
    err_path = Path(cwd) / f"stderr_{time.monotonic_ns()}.txt"
    mem_bytes = (mem_mb + 64) * 1024 * 1024
    with open(stdin_path, "rb") if stdin_path else open(os.devnull, "rb") as fin, \
            open(stdout_path, "wb") if stdout_path else open(os.devnull, "wb") as fout, \
            open(err_path, "wb") as ferr:
        start = time.monotonic()
        proc = subprocess.Popen([str(a) for a in args], stdin=fin, stdout=fout, stderr=ferr, cwd=cwd,
                                preexec_fn=lt._limits(mem_bytes, int(time_limit_s) + 1, 512 * 1024 * 1024))
        try:
            rc = proc.wait(timeout=time_limit_s)
            status = "OK" if rc == 0 else ("TLE" if rc == -signal.SIGXCPU else "RE")
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            status = "TLE"
        elapsed = time.monotonic() - start
    lines = [ln.strip() for ln in err_path.read_bytes()[-4000:].decode(errors="replace").splitlines() if ln.strip()]
    err_path.unlink(missing_ok=True)
    return {"status": status, "time": round(elapsed, 3), "message": lines[-1][:300] if lines else ""}


def normalise(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").rstrip()
    return text + "\n" if text else ""


def input_key(text: str) -> str:
    """Fingerprint of a test, blind to whitespace and line layout: two inputs with the same tokens
    in the same order get the same key (used to spot copies of the statement samples and repeated
    tests; it changes no verdict)."""
    return hashlib.sha1(" ".join((text or "").split()).encode()).hexdigest()[:16]


class Judge:
    def __init__(self, step1_dir="data/step1", cache="data/step2/cache", n_correct=3, seed=0,
                 time_margin=1.5, max_input_bytes=1_000_000, tmp_root=None, keep_problems=64,
                 max_generated_bytes=64_000_000, gen_timeout=10.0, gen_memory_mb=1024, python=None,
                 confirm_runs=2):
        self.problems_path = str(Path(step1_dir) / "graph_tree_problems.parquet")
        self.max_generated_bytes, self.gen_timeout, self.gen_memory_mb = max_generated_bytes, gen_timeout, gen_memory_mb
        self.confirm_runs = confirm_runs
        self.python = python or sys.executable
        self.n_correct, self.seed, self.time_margin = max(2, n_correct), seed, time_margin
        self.max_input_bytes = max_input_bytes
        self.keep_problems = keep_problems
        lt.CFG.update(cache=str(Path(cache).resolve()), checker_timeout=10.0, gen_timeout=10.0)
        if not (Path(cache) / "testlib.h").exists():
            raise SystemExit(f"{cache}/testlib.h not found: point --cache to label_targets' cache/ folder")
        self.root = Path(tempfile.mkdtemp(prefix="judge_", dir=tmp_root))
        atexit.register(shutil.rmtree, self.root, ignore_errors=True)
        self._problems: OrderedDict[str, dict] = OrderedDict()
        self._calls = 0

    # ------------------------------------------------------------------ setup per problem
    def problem(self, pid: str) -> dict:
        """Compile validator, checker and references once per problem (kept in an LRU)."""
        if pid in self._problems:
            self._problems.move_to_end(pid)
            return self._problems[pid]
        table = pq.read_table(self.problems_path, columns=JUDGE_COLS, filters=[("id", "==", pid)])
        if table.num_rows == 0:
            raise KeyError(f"problem {pid} not in {self.problems_path}")
        row = table.slice(0, 1).to_pylist()[0]
        work = self.root / pid
        work.mkdir(exist_ok=True)
        prob = {"id": pid, "work": work, "time_limit": row["time_limit"],
                "memory_limit": row["memory_limit"], "error": None, "refs": []}
        for name in ("validator", "checker"):
            ok, err = lt.compile_cached(row[name] or "", work / name)
            if not ok:
                prob["error"] = f"{name}_compile_error: {err[-300:]}"
            prob[name] = work / name

        # Same references as label_targets.py: same seed string, same shuffle, same order.
        rng = random.Random(f"{self.seed}-{pid}")
        correct = [s["code"] for s in row["correct_submissions"] if s["language"] == "cpp"]
        rng.shuffle(correct)
        for code in correct[: self.n_correct * 3]:
            exe = work / f"ref{len(prob['refs'])}"
            ok, _ = lt.compile_cached(code, exe)
            if ok:
                prob["refs"].append(exe)
            if len(prob["refs"]) == self.n_correct:
                break
        if len(prob["refs"]) < 2 and not prob["error"]:
            prob["error"] = "not_enough_references"

        self._problems[pid] = prob
        while len(self._problems) > self.keep_problems:
            _, old = self._problems.popitem(last=False)
            shutil.rmtree(old["work"], ignore_errors=True)
        return prob

    def compile_target(self, code: str, prob: dict):
        exe = prob["work"] / ("t_" + hashlib.sha1(code.encode()).hexdigest()[:16])
        if exe.exists():
            return exe, ""
        ok, err = lt.compile_cached(code, exe)
        return (exe if ok else None), err

    # ------------------------------------------------------------------ judging
    def judge(self, pid: str, input_text: str, target_code: str) -> dict:
        started = time.monotonic()
        res = self._judge(pid, input_text, target_code)
        res["seconds"] = round(time.monotonic() - started, 3)
        return res

    def judge_generator(self, pid: str, generator_code: str, target_code: str) -> dict:
        """Run a Python generator written by the model, then judge the input it prints.
        Extra result: generator_error (crash, timeout, no output, output too large)."""
        started = time.monotonic()
        res = self._run_generator(pid, generator_code)
        if "input" in res:
            text = res.pop("input")
            gen_info = res
            res = self._judge(pid, text, target_code, max_bytes=self.max_generated_bytes)
            res["generator"] = gen_info
        res["seconds"] = round(time.monotonic() - started, 3)
        return res

    def _run_generator(self, pid: str, code: str) -> dict:
        if not (code or "").strip():
            return {"result": "generator_error", "how": "empty"}
        prob = self.problem(pid)
        self._calls += 1
        gen_dir = prob["work"] / f"gen{self._calls}"
        gen_dir.mkdir()
        try:
            src, out = gen_dir / "gen.py", gen_dir / "gen.out"
            src.write_text(code)
            # -I: isolated mode (ignores PYTHON* variables and the user's site-packages).
            r = run_capture([self.python, "-I", src], None, out, self.gen_timeout, self.gen_memory_mb, gen_dir)
            size = out.stat().st_size if out.exists() else 0
            info = {"gen_status": r["status"], "gen_time": r["time"], "bytes": size}
            if r["status"] != "OK":
                return {"result": "generator_error", "how": r["status"], "message": r["message"], **info}
            if size == 0:
                return {"result": "generator_error", "how": "no_output", **info}
            if size > self.max_generated_bytes:
                return {"result": "generator_error", "how": "too_large", **info}
            return {"input": out.read_text(errors="replace"), **info}
        finally:
            shutil.rmtree(gen_dir, ignore_errors=True)

    def _judge(self, pid, input_text, target_code, max_bytes=None) -> dict:
        prob = self.problem(pid)
        if prob["error"]:
            return {"result": "judge_error", "how": prob["error"]}

        text = normalise(input_text or "")
        size = len(text.encode())
        if size == 0:
            return {"result": "invalid_input", "how": "empty"}
        if size > (max_bytes or self.max_input_bytes):
            return {"result": "invalid_input", "how": "too_large", "bytes": size}

        self._calls += 1
        run_dir = prob["work"] / f"run{self._calls}"
        run_dir.mkdir()
        try:
            inp = run_dir / "input.txt"
            inp.write_text(text)
            val = run_capture([prob["validator"]], inp, None, 10.0, 1024, run_dir)
            if val["status"] != "OK":
                return {"result": "invalid_input", "how": "validator", "message": val["message"], "bytes": size}
            key = input_key(text)

            # Expected answer: the first output two references agree on (checker says OK).
            limit = prob["time_limit"] / 1000
            tl = limit * self.time_margin
            outs, answer, ref_status = [], None, []
            for r_i, ref in enumerate(prob["refs"]):
                out = run_dir / f"ref{r_i}.out"
                r = lt.run([ref], inp, out, tl, prob["memory_limit"], run_dir)
                ref_status.append(r["status"])
                if r["status"] != "OK":
                    continue
                for prev in outs:
                    if lt.check(prob["checker"], inp, out, prev, run_dir) == "OK":
                        answer = prev
                        break
                if answer:
                    break
                outs.append(out)
            if not answer:
                how = "refs_disagree" if len(outs) >= 2 else "refs_failed"
                return {"result": "no_reference_answer", "how": how, "ref_status": ref_status, "bytes": size,
                        "input_key": key}

            exe, err = self.compile_target(target_code, prob)
            if exe is None:
                return {"result": "judge_error", "how": "target_compile_error", "error": err[-300:]}
            out = run_dir / "target.out"
            r = lt.run([exe], inp, out, tl, prob["memory_limit"], run_dir)
            if r["status"] == "TLE":  # rerun once, as in label_targets.py
                r = lt.run([exe], inp, out, tl, prob["memory_limit"], run_dir)
            base = {"bytes": size, "time": r["time"], "time_ratio": round(r["time"] / limit, 3), "input_key": key}
            how = self._outcome(r, prob, inp, out, answer, run_dir)
            if how == "CHECKER_ERROR":
                return {"result": "judge_error", "how": "checker_error", **base}
            if how == "OK":
                return {"result": "not_hacked", "how": "OK", **base}
            # A hack must be reproducible: some wrong submissions have undefined behaviour
            # and crash on some runs only. Re-run; every run must fail.
            reruns = []
            # A TLE was already re-run once above; re-running it again costs seconds.
            for _ in range(self.confirm_runs if how != "TLE" else 0):
                r2 = lt.run([exe], inp, out, tl, prob["memory_limit"], run_dir)
                reruns.append(self._outcome(r2, prob, inp, out, answer, run_dir))
            if "OK" in reruns:
                return {"result": "flaky_hack", "how": how, "reruns": reruns, **base}
            return {"result": "hacked", "how": how, **base}
        finally:
            shutil.rmtree(run_dir, ignore_errors=True)

    def _outcome(self, r, prob, inp, out, answer, run_dir) -> str:
        """TLE / RE / WA / OK / CHECKER_ERROR for one run of the target."""
        if r["status"] in ("TLE", "RE"):
            return r["status"]
        return lt.check(prob["checker"], inp, out, answer, run_dir)


# ---------------------------------------------------------------------- parallel helper

_WORKER: Judge | None = None


def _init(kwargs):
    global _WORKER
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _WORKER = Judge(**kwargs)


def _one(task):
    key, pid, payload, code, *kind = task
    try:
        if kind and kind[0] == "generator":
            return key, _WORKER.judge_generator(pid, payload, code)
        return key, _WORKER.judge(pid, payload, code)
    except Exception as e:  # never lose a whole batch to one bad problem
        return key, {"result": "judge_error", "how": "exception", "error": repr(e)[-300:]}


def judge_many(tasks, workers=8, **judge_kwargs):
    """tasks: iterable of (key, problem_id, input_text, target_code), or
    (key, problem_id, generator_code, target_code, "generator"). Yields (key, result)
    as they finish. Sort tasks by problem id so each worker reuses compiled programs."""
    ctx = get_context("spawn")
    with ctx.Pool(workers, initializer=_init, initargs=(judge_kwargs,)) as pool:
        yield from pool.imap_unordered(_one, list(tasks), chunksize=4)


# ---------------------------------------------------------------------- command line

def read_gz(path: Path) -> str:
    with gzip.open(path, "rt", errors="replace") as f:
        return f.read()


def wrong_code(step1: Path, pid: str, sub_index: int) -> str:
    t = pq.read_table(step1 / "graph_tree_problems.parquet", columns=["id", "incorrect_submissions"],
                      filters=[("id", "==", pid)])
    return t.slice(0, 1).to_pylist()[0]["incorrect_submissions"][sub_index]["code"]


def selfcheck(args):
    """Replay the saved tests. Expected: failing test -> hacked; passes_all -> never hacked."""
    step1, step2 = Path(args.step1_dir), Path(args.step2_dir)
    labels = [r for r in pq.read_table(step2 / "labels.parquet").to_pylist()
              if r["split"] == args.split and (step2 / "tests" / r["id"]).is_dir()]
    if not labels:
        raise SystemExit(f"no labels with saved tests in {step2}/tests for split {args.split}")
    pids = sorted({r["id"] for r in labels})
    random.Random(args.seed).shuffle(pids)
    pids = set(pids[: args.n])

    codes = {}
    for pid in pids:
        subs = pq.read_table(step1 / "graph_tree_problems.parquet", columns=["id", "incorrect_submissions"],
                             filters=[("id", "==", pid)]).slice(0, 1).to_pylist()[0]["incorrect_submissions"]
        codes[pid] = subs

    tasks = []
    for r in labels:
        if r["id"] not in pids:
            continue
        folder = step2 / "tests" / r["id"]
        code = codes[r["id"]][r["sub_index"]]["code"]
        if r["label"] == "fails_tests" and r["failing_test"] is not None:
            f = folder / f"{r['failing_test']:03d}.in.gz"
            if f.exists():
                tasks.append(((r["id"], r["sub_index"], "fails_tests", f.name), r["id"], read_gz(f), code))
        elif r["label"] == "passes_all":
            files = sorted(folder.glob("*.in.gz"))[: args.tests_per_hard]
            for f in files:
                tasks.append(((r["id"], r["sub_index"], "passes_all", f.name), r["id"], read_gz(f), code))
    tasks.sort(key=lambda t: t[1])
    print(f"{len(pids)} problems, {len(tasks)} judge calls with {args.workers} workers", flush=True)

    # No size cap here: saved tests can be large; the cap is only for model outputs.
    kw = dict(step1_dir=args.step1_dir, cache=args.cache or str(step2 / "cache"), seed=args.seed,
              max_input_bytes=10**9)
    table = Counter()
    mismatches = []
    started = time.monotonic()
    for n, ((pid, sub, label, test), res) in enumerate(judge_many(tasks, args.workers, **kw), 1):
        table[(label, res["result"])] += 1
        expected = "hacked" if label == "fails_tests" else "not_hacked"
        if res["result"] != expected:
            mismatches.append({"id": pid, "sub_index": sub, "label": label, "test": test, **res})
        if n % 200 == 0:
            print(f"  {n}/{len(tasks)}  {time.monotonic() - started:.0f}s", flush=True)

    print("\nlabel from label_targets  ->  judge result : count")
    for (label, result), c in sorted(table.items()):
        ok = (label == "fails_tests") == (result == "hacked") and result in ("hacked", "not_hacked")
        print(f"  {label:<12} -> {result:<20}: {c:5}  {'ok' if ok else 'MISMATCH'}")
    out = Path(args.step2_dir) / f"selfcheck_{args.split}.jsonl"
    with open(out, "w") as f:
        for m in mismatches:
            f.write(json.dumps(m) + "\n")
    print(f"{len(mismatches)} mismatches written to {out}")
    print(f"{time.monotonic() - started:.0f}s total")


def one(args):
    step1, step2 = Path(args.step1_dir), Path(args.step2_dir)
    code = Path(args.code).read_text() if args.code else wrong_code(step1, args.problem, args.sub_index)
    j = Judge(step1_dir=args.step1_dir, cache=args.cache or str(step2 / "cache"))
    if bool(args.input) == bool(args.generator):
        raise SystemExit("give exactly one of --input or --generator")
    if args.generator:
        res = j.judge_generator(args.problem, Path(args.generator).read_text(), code)
    else:
        res = j.judge(args.problem, Path(args.input).read_text(), code)
    print(json.dumps(res, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("selfcheck", "one"):
        p = sub.add_parser(name)
        p.add_argument("--step1-dir", default="data/step1")
        p.add_argument("--step2-dir", default="data/step2")
        p.add_argument("--cache", default=None, help="default: <step2-dir>/cache")
        p.add_argument("--seed", type=int, default=0)
    s = sub.choices["selfcheck"]
    s.add_argument("--split", default="test")
    s.add_argument("--n", type=int, default=60, help="number of problems")
    s.add_argument("--tests-per-hard", type=int, default=5, help="saved tests replayed per passes_all")
    s.add_argument("--workers", type=int, default=8)
    o = sub.choices["one"]
    o.add_argument("--problem", required=True)
    o.add_argument("--input", default=None, help="text file with the test input")
    o.add_argument("--generator", default=None, help="Python file that prints the test input")
    o.add_argument("--sub-index", type=int, default=0, help="index in incorrect_submissions")
    o.add_argument("--code", default=None, help="C++ file to judge instead of a stored submission")
    args = ap.parse_args()
    selfcheck(args) if args.cmd == "selfcheck" else one(args)


if __name__ == "__main__":
    main()

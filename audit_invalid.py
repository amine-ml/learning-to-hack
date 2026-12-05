#!/usr/bin/env python3
"""
Audit of "invalid_input" answers: are the tests really wrong, or only badly laid out?

For every answer of a run that the validator rejected, the test is rebuilt (the
program is run again, or the raw test taken as written) and validated again after
cleanups applied one after another:
  v1 trailing spaces/tabs removed at the end of each line
  v2 + runs of spaces/tabs inside a line reduced to one space, leading spaces removed
  v3 + blank lines removed
  v4 + brackets and commas replaced by spaces (e.g. a printed Python list "[1, 2, 3]")
  v5 line layout repaired from v3, guided by the validator: a line break where a space is
     expected joins the two lines; too many values on a line ("Expected EOLN") splits it
     after the value that lets the validator read furthest. Values are never changed,
     added or removed: only spaces and line breaks move.
v1-v3 and v5 only change whitespace: a test valid after them was valid in substance.
v4 changes characters of the test: reported, not meant to be counted as valid.
Each rescued test is then judged in full (correct solutions + wrong submission), to
see whether a stricter-than-needed layout rule cost hacks.

Run (CPU only):
  python audit_invalid.py --run /Data/$USER/e0/Qwen3-1.7B_val_nothink_s0.jsonl \
      --eval-dir /Data/$USER/eval --split val --step1-dir data/step1 --step2-dir /Data/$USER/step2
Writes <run>.audit.json (counts) and <run>.audit_examples.txt (examples to read).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import tempfile
from collections import Counter
from multiprocessing import get_context
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import judge as judge_mod  # noqa: E402

LEVELS = ["v0_as_judged", "v1_trailing_spaces", "v2_inner_spaces", "v3_blank_lines", "v4_brackets_commas",
          "v5_line_layout"]
WHITESPACE_LEVELS = ("v1_trailing_spaces", "v2_inner_spaces", "v3_blank_lines", "v5_line_layout")


def variants(text: str) -> list[tuple[str, str]]:
    v0 = judge_mod.normalise(text)
    v1 = "\n".join(ln.rstrip(" \t") for ln in v0.split("\n"))
    v2 = "\n".join(re.sub(r"[ \t]+", " ", ln).strip() for ln in v1.split("\n"))
    v3 = "\n".join(ln for ln in v2.split("\n") if ln.strip())
    v4 = "\n".join(re.sub(r" +", " ", re.sub(r"[\[\](),]", " ", ln)).strip() for ln in v3.split("\n"))
    v4 = "\n".join(ln for ln in v4.split("\n") if ln.strip())
    return [(name, judge_mod.normalise(t)) for name, t in zip(LEVELS, (v0, v1, v2, v3, v4))]


def describe(message: str) -> str:
    """'Unexpected character #32, but ...' -> name the character (space, tab, '[' ...)."""
    m = re.search(r"Unexpected character #(-?\d+)", message or "")
    if not m:
        return re.sub(r"-?\d+", "N", message or "(no message)")[:120]
    code = int(m.group(1))
    name = {32: "space", 9: "tab", 10: "line break", 13: "carriage return", -1: "end of file"}.get(
        code, repr(chr(code)) if 0 <= code < 0x110000 else str(code))
    exp = re.search(r"but '(.*?)' expected", message)
    expected = {"\\n": "line break", " ": "space"}.get(exp.group(1), exp.group(1)) if exp else "?"
    return f"Unexpected character {name}, expected {expected}"


_J = None


def _init(kw):
    global _J
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _J = judge_mod.Judge(**kw)


def _validate(pid: str, text: str) -> tuple[bool, str]:
    prob = _J.problem(pid)
    if prob["error"]:
        return False, prob["error"]
    with tempfile.TemporaryDirectory(dir=prob["work"]) as d:
        inp = Path(d) / "input.txt"
        inp.write_text(text)
        r = judge_mod.run_capture([prob["validator"]], inp, None, 10.0, 1024, d)
    return r["status"] == "OK", r["message"]


LINE_RE = re.compile(r"\(stdin, line (\d+)\)")


def _error_line(msg: str) -> int:
    m = LINE_RE.search(msg or "")
    return int(m.group(1)) if m else 0


def reflow(pid: str, text: str, max_steps: int = 400, budget_s: float = 30.0) -> tuple[bool, str, int]:
    """Repair line layout with the validator as a guide; values are never changed.
    Returns (valid, final_text, steps); steps = -1 when the time budget ran out.
    - "Unexpected character #10 ... expected" at line L: a line break where a space was
      wanted, so line L continues on the next line: join them.
    - "Expected EOLN" at line L: too many values on line L. Split it after k values,
      with k found by binary search: a split too early makes the validator complain
      about the line break at line L (#10), too late gives Expected EOLN at line L again."""
    import time as _time
    deadline = _time.monotonic() + budget_s
    lines = text.rstrip("\n").split("\n")

    def check(ls):
        return _validate(pid, "\n".join(ls) + "\n")

    ok, msg = check(lines)
    last_k = None
    for step in range(max_steps):
        if ok:
            return True, "\n".join(lines) + "\n", step
        if _time.monotonic() > deadline:
            return False, "\n".join(lines) + "\n", -1
        L = _error_line(msg)
        if not 1 <= L <= len(lines):
            break
        i = L - 1
        if "Unexpected character #10" in msg and "expected" in msg and i + 1 < len(lines):
            lines = lines[:i] + [lines[i] + " " + lines[i + 1]] + lines[i + 2:]
            ok, msg = check(lines)
        elif "Expected EOLN" in msg:
            toks = lines[i].split(" ")
            lo, hi, found = 1, len(toks) - 1, None
            first = last_k if last_k and last_k < len(toks) else None
            while lo <= hi:
                k, first = (first, None) if first else ((lo + hi) // 2, None)
                cand = lines[:i] + [" ".join(toks[:k]), " ".join(toks[k:])] + lines[i + 1:]
                c_ok, c_msg = check(cand)
                c_line = _error_line(c_msg)
                if c_ok or c_line > L:
                    found = (cand, c_ok, c_msg)       # reads past line L: right split
                    break
                if "Unexpected character #10" in c_msg and c_line == L:
                    lo = k + 1                         # too few values kept on line L
                elif "Expected EOLN" in c_msg and c_line == L:
                    hi = k - 1                         # still too many
                else:
                    break                              # another error on line L: not layout
            if found is None:
                break
            last_k = k                                 # rows on one line usually share a width
            lines, ok, msg = found
        else:
            break                                      # not a layout error
    return ok, "\n".join(lines) + "\n", max_steps


def _audit(task):
    key, pid, code, kind, target_code = task
    try:
        if kind == "literal":
            text = code
        else:
            g = _J._run_generator(pid, code)
            if "input" not in g:
                return key, {"status": "generator_failed_now", "how": g.get("how")}
            text = g["input"]
        out = {"status": "ok", "head": text[:400], "bytes": len(text.encode())}
        vs = variants(text)
        for name, t in vs:
            if not t.strip():
                continue
            ok, msg = _validate(pid, t)
            if name == "v0_as_judged":
                out["message"] = msg
                if ok:  # valid now: e.g. a random generator that printed something else this time
                    out.update(first_valid="v0_as_judged")
                    break
            elif ok:
                out["first_valid"] = name
                out["fixed_head"] = t[:400]
                out["judged"] = _J.judge(pid, t, target_code)["result"] if name != "v4_brackets_commas" else None
                break
        if "first_valid" not in out:  # v5: line layout, starting from the v3 text
            ok, fixed, steps = reflow(pid, dict(vs)["v3_blank_lines"])
            if steps == -1:
                out["layout_repair"] = "gave_up_after_30s"
            elif ok:
                out.update(first_valid="v5_line_layout", fixed_head=fixed[:400], reflow_steps=steps,
                           judged=_J.judge(pid, fixed, target_code)["result"])
        return key, out
    except Exception as e:  # keep auditing the rest
        return key, {"status": "audit_error", "error": repr(e)[-200:]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="a run_e0 results file (.jsonl)")
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--step1-dir", default="data/step1")
    ap.add_argument("--step2-dir", default="data/step2")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="audit a random subset of N invalid answers")
    ap.add_argument("--examples", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    run = Path(args.run)
    rows = [json.loads(line) for line in open(run) if line.strip()]
    targets = {t["target_id"]: t["code"] for t in
               pq.read_table(Path(args.eval_dir) / f"{args.split}_targets.parquet").to_pylist()}
    bad = [(i, r) for i, r in enumerate(rows) if r["result"] == "invalid_input" and r.get("code")]
    if args.limit:
        bad = random.Random(args.seed).sample(bad, min(args.limit, len(bad)))
    print(f"{run.name}: {len(bad)} invalid answers to audit", flush=True)
    tasks = sorted(((i, r["id"], r["code"], r.get("answer_kind", "program"), targets[r["target_id"]]) for i, r in bad),
                   key=lambda t: t[1])

    kw = dict(step1_dir=args.step1_dir, cache=str(Path(args.step2_dir) / "cache"), max_input_bytes=64_000_000)
    res = {}
    with get_context("spawn").Pool(args.workers, initializer=_init, initargs=(kw,)) as pool:
        for n, (i, out) in enumerate(pool.imap_unordered(_audit, tasks, chunksize=4), 1):
            res[i] = out
            if n % 200 == 0:
                print(f"  {n}/{len(tasks)}", flush=True)

    audited = [o for o in res.values() if o["status"] == "ok"]
    first = Counter(o.get("first_valid", "still_invalid") for o in audited)
    judged = Counter((o["first_valid"], o.get("judged")) for o in audited
                     if o.get("first_valid") in WHITESPACE_LEVELS)
    reasons = Counter(describe(o.get("message", "")) for o in audited)
    whitespace_fixed = sum(first[k] for k in WHITESPACE_LEVELS)
    report = {
        "run": run.name, "invalid_answers": len(bad), "audited": len(audited),
        "not_audited": dict(Counter(o["status"] for o in res.values() if o["status"] != "ok")),
        "valid_after_cleanup_level": {k: first[k] for k in LEVELS + ["still_invalid"] if first[k]},
        "valid_after_whitespace_only (v1-v3, v5)": whitespace_fixed,
        "layout_repair_gave_up (counted as invalid)": sum(o.get("layout_repair") == "gave_up_after_30s" for o in audited),
        "share_of_invalid_that_were_whitespace_only": round(whitespace_fixed / max(1, len(audited)), 4),
        "rescued_by_whitespace_then_judged": {f"{a} -> {b}": c for (a, b), c in judged.most_common()},
        "rejection_reasons (char named)": dict(reasons.most_common(15)),
    }
    out_json = run.with_suffix(".audit.json")
    out_json.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

    rng = random.Random(args.seed)
    picks = rng.sample(audited, min(args.examples, len(audited)))
    picks.sort(key=lambda o: o.get("first_valid", "z"))
    with open(run.with_suffix(".audit_examples.txt"), "w") as f:
        for o in picks:
            f.write("=" * 78 + "\n")
            f.write(f"validator: {o.get('message')}\nfirst valid after: {o.get('first_valid', 'never')}"
                    f"{'  -> judged: ' + str(o.get('judged')) if o.get('judged') else ''}\n")
            f.write("--- test as printed (repr, first 400 chars) ---\n" + repr(o["head"]) + "\n")
            if o.get("fixed_head"):
                f.write("--- after cleanup ---\n" + repr(o["fixed_head"]) + "\n")
    print(f"\nwritten {out_json.name} and {run.with_suffix('.audit_examples.txt').name}")


if __name__ == "__main__":
    main()

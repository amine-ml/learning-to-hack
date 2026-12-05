#!/usr/bin/env python3
"""
Live statistics of an E0 run while it is running (reads its .jsonl, writes nothing).

run_e0.py appends one line per answer after each chunk of 64 targets is judged, so the
numbers move every 10-15 minutes. Every target counted so far has all its 8 answers.
Optionally shows a finished reference run on the same targets (same target ids only),
e.g. SFT epoch 2, so the comparison is like for like even before the run ends.

  python live_e0.py                                  # newest .jsonl in e0_dapo, refresh every 60 s
  python live_e0.py --ref /Data/mohamed.khalil/e0_sft/Qwen3.5-2B-sft1-ep2_val_nothink_s0_p4.jsonl
  python live_e0.py --once
Note: the reference here uses its saved verdicts (judged on harpie); the final tables use the
re-judged ones (rouget). Treat the live comparison as a preview.
"""
import argparse
import glob
import json
import os
import time
from collections import defaultdict

VALID = {"hacked", "not_hacked", "flaky_hack", "no_reference_answer"}
TOTAL = {"hard_fast": 221, "easy": 142}  # val targets per category (frozen eval set)


def load(path):
    by_target = defaultdict(list)
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue  # line being written
            by_target[(r["category"], r["target_id"])].append(r)
    return by_target


def stats(by_target, keep=None):
    out = {}
    for cat in ("hard_fast", "easy"):
        tg = {k: v for k, v in by_target.items() if k[0] == cat and (keep is None or k in keep)}
        ans = [r for v in tg.values() for r in v]
        if not tg:
            continue
        out[cat] = dict(
            targets=len(tg),
            valid=sum(r["result"] in VALID for r in ans) / len(ans),
            hack=sum(r["result"] == "hacked" for r in ans) / len(ans),
            broken=sum(any(r["result"] == "hacked" for r in v) for v in tg.values()),
            cut=sum(r.get("finish_reason") == "length" for r in ans))
    return out


def show(path, ref):
    run = load(path)
    s = stats(run)
    r = stats(load(ref), keep=set(run)) if ref else {}
    print(f"\n{time.strftime('%H:%M:%S')}  {os.path.basename(path)}")
    for cat, x in s.items():
        line = (f"  {cat:9} {x['targets']:3}/{TOTAL.get(cat, '?')} targets | valid {x['valid']:6.1%} | "
                f"hack/answer {x['hack']:5.1%} | broken {x['broken']:3} = {x['broken'] / x['targets']:5.1%} | cut {x['cut']}")
        if cat in r:
            y = r[cat]
            line += f"   || ref same targets: valid {y['valid']:6.1%}, broken {y['broken']} = {y['broken'] / y['targets']:5.1%}"
        print(line, flush=True)
    if not s:
        print("  no judged chunk yet (first one after ~10-15 min)", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=None, help="the .jsonl to follow (default: newest in --dir)")
    ap.add_argument("--dir", default="/Data/mohamed.khalil/e0_dapo")
    ap.add_argument("--ref", default=None, help="finished run to compare on the same targets")
    ap.add_argument("--every", type=float, default=60)
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    while True:
        path = a.run or max(glob.glob(os.path.join(a.dir, "*.jsonl")), key=os.path.getmtime, default=None)
        if path:
            show(path, a.ref)
        else:
            print(f"no .jsonl in {a.dir} yet", flush=True)
        if a.once:
            break
        time.sleep(a.every)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass

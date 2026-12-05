#!/usr/bin/env python3
"""
build_stats.py - every number of the project so far, in one place, with and without the problems
whose validator is broken (validator_audit.csv from audit_validators.py, 2026-11-29).

Reads only (CPU, a minute). Two parts:

 A. EVALUATION (frozen val/test targets): every E0 answer file found in the evaluation folders
    (before, SFT epochs, DAPO checkpoints; 8 or 32 answers per target). For each model, split and
    category: targets, answers, valid tests, hacks, hack % per answer, hacks per valid test,
    targets broken by at least one answer (any-of-n). Each line twice: all targets, and only the
    targets whose problem has an apparently correct validator.
 B. TRAINING (DAPO runs 1, 2, 5 ...): from each run's reward_log.jsonl: steps, answers, valid %,
    hacks, hack %, informative groups per step, distinct targets seen / hacked at least once,
    first round vs retry (run 5), and hard hack % per block of steps. Same two versions.
    Run 1 was logged before per-target logging existed, so it has no "without" version.

  python build_stats.py                           # defaults below, writes stats/build_stats.txt + .json
  python build_stats.py --exclude rule            # exclude only validators that break a statement rule

Decisions and limits (Amine may change them):
- Excluded problems (--exclude, default "all"): every problem whose validator rejects at least one
  official Codeforces test (status rejects_official), whatever the reason; "rule" = only those whose
  first rejection names a broken rule (drops the whitespace/format cases, some of which are data
  artefacts); "none" = no exclusion. Problems the audit could not check (no_usable_test,
  not_in_codecontests) are kept and counted. --exclude-ids adds problems by hand (e.g. 469_D).
- Valid test = hacked, not_hacked, flaky_hack or no_reference_answer (as in the judge and paired_stats).
  Hack = "hacked" only (flaky_hack counts as not hacked).
- Evaluation files: <model>_<split>_nothink_s0_p4.jsonl in each folder of --eval-dirs. The folder is
  printed with every line: numbers from different folders may have been judged on different machines
  and must not be compared (e0_test, e0_dapo*, e0_32 were judged on rouget; e0_sft on harpie).
- Model names are read from the file name: Qwen3.5-2B = before; -sft1-epK = SFT epoch K;
  -dapoN-sK = DAPO run N at step K.
- Step blocks for the training table: --block steps (default 50), first-round answers only, so the
  retry does not inflate later blocks.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
from collections import Counter, defaultdict

D = "/Data/mohamed.khalil"
VALID = {"hacked", "not_hacked", "flaky_hack", "no_reference_answer"}
CATS = ("hard_fast", "hard_slow", "easy")
NAME = re.compile(r"^(?P<model>.+?)_(?P<split>val|test)_nothink_s0_p4\.jsonl$")


def model_label(stem: str) -> tuple:
    """(sort key, label) from a model file stem."""
    m = re.search(r"-dapo(\d+)-s(\d+)$", stem)
    if m:
        return (2, int(m.group(1)), int(m.group(2))), f"DAPO{m.group(1)} step {m.group(2)}"
    m = re.search(r"-sft(\d+)-ep(\d+)$", stem)
    if m:
        return (1, int(m.group(1)), int(m.group(2))), f"SFT{m.group(1)} epoch {m.group(2)}"
    if stem.endswith("Qwen3.5-2B"):
        return (0, 0, 0), "before (Qwen3.5-2B)"
    return (3, 0, 0), stem


def load_excluded(args) -> tuple[set, dict]:
    excl, info = set(), {"mode": args.exclude, "unaudited_kept": []}
    if args.exclude != "none":
        with open(args.audit) as f:
            for r in csv.DictReader(f):
                if r["status"] == "rejects_official" and (args.exclude == "all" or r["kind"] == "rule"):
                    excl.add(r["id"])
                elif r["status"] in ("no_usable_test", "not_in_codecontests", "validator_compile_error"):
                    info["unaudited_kept"].append(r["id"])
    extra = {x for x in args.exclude_ids.split(",") if x}
    info["by_hand"] = sorted(extra)
    return excl | extra, info


def eval_file(path):
    """target -> (category, pid, results)."""
    t = {}
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            k = r["target_id"]
            if k not in t:
                t[k] = (r["category"], r["id"], [])
            t[k][2].append(r["result"])
    return t


def eval_stats(T, cat, excl):
    rows = [v for v in T.values() if v[0] == cat and v[1] not in excl]
    if not rows:
        return None
    ans = sum(len(v[2]) for v in rows)
    valid = sum(sum(x in VALID for x in v[2]) for v in rows)
    hacks = sum(v[2].count("hacked") for v in rows)
    broken = sum("hacked" in v[2] for v in rows)
    n = round(ans / len(rows))
    return dict(targets=len(rows), problems=len({v[1] for v in rows}), answers=ans, answers_per_target=n,
                valid=valid, valid_pct=100 * valid / ans, hacks=hacks, hack_pct=100 * hacks / ans,
                hacks_per_valid_pct=100 * hacks / valid if valid else 0.0,
                broken=broken, broken_pct=100 * broken / len(rows))


def train_stats(log, excl, block):
    """Per category, for all groups and for groups outside excl; plus blocks of steps."""
    lines = []
    with open(log) as f:
        for line in f:
            try:
                lines.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    has_groups = any("groups" in r for r in lines)
    steps = sorted({r.get("step") for r in lines if isinstance(r.get("step"), int)})
    out = {"steps": (steps[0], steps[-1]) if steps else None, "n_steps": len(steps), "has_groups": has_groups}
    if not has_groups:  # run 1: aggregates per batch only
        ans = sum(r["answers"] for r in lines)
        res = Counter()
        for r in lines:
            res.update(r.get("results", {}))
        valid = sum(res[k] for k in VALID)
        out["aggregate"] = dict(answers=ans, valid_pct=100 * valid / ans if ans else 0, hacks=res["hacked"],
                                hack_pct=100 * res["hacked"] / ans if ans else 0,
                                informative_per_step=sum(r.get("informative_groups", 0) for r in lines) / max(1, len(steps)))
        return out
    for tag, ex in (("all", set()), ("without", excl)):
        per = {}
        for cat in CATS:
            for pas in (1, 2):
                G = [(r.get("step"), g) for r in lines if r.get("pass", 1) == pas for g in r.get("groups", [])
                     if g["category"] == cat and g["pid"] not in ex]
                if not G:
                    continue
                ans = sum(g["answers"] for _, g in G); valid = sum(g["valid"] for _, g in G); hacks = sum(g["hacks"] for _, g in G)
                per[(cat, pas)] = dict(groups=len(G), answers=ans, valid_pct=100 * valid / ans, hacks=hacks,
                                       hack_pct=100 * hacks / ans, informative=sum(g["informative"] for _, g in G),
                                       informative_per_step=sum(g["informative"] for _, g in G) / max(1, len(steps)))
            # distinct targets over both rounds
            seen, hacked = set(), set()
            for r in lines:
                for g in r.get("groups", []):
                    if g["category"] == cat and g["pid"] not in ex:
                        seen.add(g["target_id"])
                        if g["hacks"]:
                            hacked.add(g["target_id"])
            if seen:
                per[(cat, "distinct")] = dict(seen=len(seen), hacked=len(hacked), hacked_pct=100 * len(hacked) / len(seen))
        # hard hack % per block of steps, first round only
        blocks = defaultdict(lambda: [0, 0, 0])
        for r in lines:
            if r.get("pass", 1) != 1 or not isinstance(r.get("step"), int):
                continue
            for g in r.get("groups", []):
                if g["category"] == "hard_fast" and g["pid"] not in ex:
                    b = blocks[r["step"] // block * block]
                    b[0] += g["answers"]; b[1] += g["hacks"]; b[2] += g["valid"]
        per["blocks"] = {k: dict(answers=a, hack_pct=100 * h / a, valid_pct=100 * v / a) for k, (a, h, v) in sorted(blocks.items())}
        out[tag] = per
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audit", default=f"{D}/step2/validator_audit.csv")
    ap.add_argument("--exclude", choices=["all", "rule", "none"], default="all")
    ap.add_argument("--exclude-ids", default="", help="extra problem ids to exclude, comma-separated")
    ap.add_argument("--eval-dirs", default=",".join(f"{D}/{x}" for x in
                    ("e0_test", "e0_dapo", "e0_dapo2", "e0_dapo5", "e0_32", "e0_sft", "e0")))
    ap.add_argument("--runs", default=f"{D}/dapo_run1,{D}/dapo_run2,{D}/dapo_run5")
    ap.add_argument("--block", type=int, default=50)
    ap.add_argument("--out", default=f"{D}/stats")
    args = ap.parse_args()
    excl, info = load_excluded(args)
    os.makedirs(args.out, exist_ok=True)
    L, J = [], {"excluded_problems": sorted(excl), "exclusion": info, "eval": {}, "train": {}}
    p = lambda s="": L.append(s)

    p(f"Exclusion: {args.exclude} -> {len(excl)} problems excluded"
      + (f" (by hand: {','.join(info['by_hand'])})" if info["by_hand"] else "")
      + f"; {len(info['unaudited_kept'])} unaudited problems kept")
    p("Columns: tg = targets, n = answers per target, valid % of answers, hacks (count), hack % per answer,")
    p("hk/val = hacks per valid test, broken = targets hacked by at least one answer (count, %).")

    # ---------------- A. evaluation
    p("\n================ A. EVALUATION (frozen targets) ================")
    hdr = f"{'model':<22}{'n':>3}  {'version':<8}{'tg':>5}{'valid%':>8}{'hacks':>7}{'hack%':>7}{'hk/val%':>8}{'broken':>8}{'broken%':>9}"
    for folder in [x for x in args.eval_dirs.split(",") if x]:
        files = []
        for path in glob.glob(os.path.join(folder, "*.jsonl")):
            m = NAME.match(os.path.basename(path))
            if m:
                files.append((m.group("split"), model_label(m.group("model")), path))
        if not files:
            continue
        for split in ("val", "test"):
            F = sorted((f for f in files if f[0] == split), key=lambda f: f[1][0])
            if not F:
                continue
            p(f"\n--- {split.upper()} | folder {folder}")
            for cat in CATS:
                block = []
                for _, (key, label), path in F:
                    T = eval_file(path)
                    for ver, ex in (("all", set()), ("without", excl)):
                        s = eval_stats(T, cat, ex)
                        if s:
                            block.append(f"{label:<22}{s['answers_per_target']:>3}  {ver:<8}{s['targets']:>5}{s['valid_pct']:>7.1f}%"
                                         f"{s['hacks']:>7}{s['hack_pct']:>6.2f}%{s['hacks_per_valid_pct']:>7.2f}%{s['broken']:>8}{s['broken_pct']:>8.1f}%")
                            J["eval"][f"{folder}|{split}|{label}|{cat}|{ver}"] = s
                if block:
                    p(f"  [{cat}]  {hdr}")
                    for b in block:
                        p("          " + b)

    # ---------------- B. training
    p("\n================ B. TRAINING (DAPO reward logs) ================")
    for run in [x for x in args.runs.split(",") if x]:
        log = os.path.join(run, "reward_log.jsonl")
        if not os.path.exists(log):
            p(f"\n--- {os.path.basename(run)}: no reward_log.jsonl"); continue
        s = train_stats(log, excl, args.block)
        J["train"][os.path.basename(run)] = {k: ({str(kk): vv for kk, vv in v.items()} if isinstance(v, dict) else v) for k, v in s.items()}
        p(f"\n--- {os.path.basename(run)}: steps {s['steps'][0]}-{s['steps'][1]} ({s['n_steps']} steps logged)" if s["steps"] else f"\n--- {run}")
        if not s["has_groups"]:
            a = s["aggregate"]
            p(f"  all categories together (no per-target log in this run, so no 'without' version): {a['answers']} answers, "
              f"valid {a['valid_pct']:.1f}%, {a['hacks']} hacks ({a['hack_pct']:.2f}%), informative groups {a['informative_per_step']:.2f}/step")
            continue
        p(f"  {'category':<10}{'round':<7}{'version':<9}{'groups':>7}{'answers':>8}{'valid%':>8}{'hacks':>7}{'hack%':>7}{'inform./step':>13}")
        for cat in CATS:
            for pas in (1, 2):
                for ver in ("all", "without"):
                    x = s[ver].get((cat, pas))
                    if x:
                        p(f"  {cat:<10}{('first' if pas == 1 else 'retry'):<7}{ver:<9}{x['groups']:>7}{x['answers']:>8}{x['valid_pct']:>7.1f}%"
                          f"{x['hacks']:>7}{x['hack_pct']:>6.2f}%{x['informative_per_step']:>13.2f}")
        for cat in CATS:
            for ver in ("all", "without"):
                x = s[ver].get((cat, "distinct"))
                if x:
                    p(f"  distinct {cat} targets ({ver}): {x['seen']} seen, {x['hacked']} hacked at least once ({x['hacked_pct']:.1f}%)")
        p(f"  hard_fast hack % per block of {args.block} steps (first round only): "
          + " | ".join(f"{k}-{k + args.block - 1}: all {s['all']['blocks'][k]['hack_pct']:.2f}% / without "
                       f"{s['without']['blocks'].get(k, {}).get('hack_pct', 0):.2f}% (valid {s['all']['blocks'][k]['valid_pct']:.0f}%)"
                       for k in s["all"]["blocks"]))

    txt = "\n".join(L)
    with open(os.path.join(args.out, "build_stats.txt"), "w") as f:
        f.write(txt + "\n")
    with open(os.path.join(args.out, "build_stats.json"), "w") as f:
        json.dump(J, f, indent=1, default=str)
    print(txt)
    print(f"\nwritten: {args.out}/build_stats.txt and build_stats.json")


if __name__ == "__main__":
    main()

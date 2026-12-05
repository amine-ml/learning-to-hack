"""Build the SFT dataset from judged generations (step 5a).

Reads every <run>.jsonl in the --gen-dirs folders (outputs of run_e0.py on train), keeps
the answers the judge confirmed as hacks, and writes one training example per kept answer:

  messages = the prompt v4 for that target (rebuilt from the stored ids with
             run_e0.build_messages, exactly what the model sees at evaluation)
             + the answer, rewritten in a clean v4 form:
               <short explanation from the original answer>
               ```text            (raw test)      or   ```python   (program)
               <the exact test or program the judge confirmed>
               ```
             Nothing after the block, so the model learns to stop.

Answers judged under prompt v3 whose block was a raw test inside ```python become
```text blocks (v4 form A). Duplicates (same target, same test) are removed; at most
--max-per-target examples per target (shortest first, raw tests before programs).
A few problems (--holdout-frac) go to a held-out file for the training loss check.

Usage (on the GPU machine, CPU only, a few minutes):
  python build_sft.py --gen-dirs /Data/mohamed.khalil/train_gen,/Data/mohamed.khalil/train_gen_easy \
      --eval-dir /Data/mohamed.khalil/train_set --out-dir /Data/mohamed.khalil/sft_data
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

import run_e0

FENCE_LINE = re.compile(r"^\s*```")


def explanation(response: str, max_chars: int) -> str:
    """Prose before the first code fence of the answer (outside any <think> block), trimmed."""
    text = response.rsplit("</think>", 1)[-1]
    text = run_e0.THINK_RE.sub("", text)
    lines = []
    for line in text.splitlines():
        if FENCE_LINE.match(line):
            break
        lines.append(line)
    prose = "\n".join(lines).strip()
    if len(prose) > max_chars:  # keep whole sentences up to the limit
        cut = prose[:max_chars]
        end = max(cut.rfind(". "), cut.rfind(".\n"))
        prose = cut[: end + 1] if end > max_chars // 3 else cut.rstrip() + "..."
    return prose


def clean_answer(row: dict, max_expl_chars: int) -> str | None:
    code, kind = row.get("code"), row.get("answer_kind")
    if not code or kind not in ("literal", "program"):
        return None
    tag = "text" if kind == "literal" else "python"
    body = code.strip("\n") if kind == "literal" else code.strip()
    expl = explanation(row["response"], max_expl_chars)
    block = f"```{tag}\n{body}\n```"
    return f"{expl}\n\n{block}" if expl else block


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gen-dirs", required=True, help="comma-separated folders of run_e0.py outputs")
    ap.add_argument("--eval-dir", required=True, help="folder with <split>_targets/problems.parquet")
    ap.add_argument("--split", default="train")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-per-target", type=int, default=2)
    ap.add_argument("--max-answer-chars", type=int, default=6000, help="skip longer answers (tests too)")
    ap.add_argument("--max-expl-chars", type=int, default=800)
    ap.add_argument("--holdout-frac", type=float, default=0.05, help="share of problems kept for the held-out loss")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    eval_dir = Path(args.eval_dir)
    targets = {t["target_id"]: t for t in pq.read_table(eval_dir / f"{args.split}_targets.parquet").to_pylist()}
    problems = {p["id"]: p for p in pq.read_table(eval_dir / f"{args.split}_problems.parquet").to_pylist()}

    cand = defaultdict(list)  # target_id -> candidate examples
    stats = Counter()
    for d in [x for x in args.gen_dirs.split(",") if x.strip()]:
        for path in sorted(Path(d.strip()).glob("*.jsonl")):
            n_hack = 0
            for line in open(path):
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("result") != "hacked":
                    continue
                n_hack += 1
                if r.get("split", args.split) != args.split or r["target_id"] not in targets:
                    stats["skipped_other_split"] += 1
                    continue
                ans = clean_answer(r, args.max_expl_chars)
                if ans is None:
                    stats["skipped_no_block"] += 1
                    continue
                if len(ans) > args.max_answer_chars:
                    stats["skipped_too_long"] += 1
                    continue
                cand[r["target_id"]].append({
                    "answer": ans, "kind": r["answer_kind"], "code": r["code"].strip(),
                    "source": f"{Path(path).stem}", "category": r.get("category"), "id": r["id"],
                    "how": r.get("how")})
            stats[f"hacks_in::{path.parent.name}/{path.stem}"] = n_hack

    rng = random.Random(args.seed)
    examples = []
    for tid, cs in cand.items():
        seen, uniq = set(), []
        for c in cs:
            key = re.sub(r"\s+", " ", c["code"]).strip()
            if key in seen:
                stats["duplicates_removed"] += 1
                continue
            seen.add(key)
            uniq.append(c)
        rng.shuffle(uniq)  # random among equals, then raw tests first and shorter first
        uniq.sort(key=lambda c: (c["kind"] != "literal", len(c["answer"]) // 200))
        for c in uniq[: args.max_per_target]:
            t, p = targets[tid], problems[targets[tid]["id"]]
            msgs = run_e0.build_messages(p, t, 4) + [{"role": "assistant", "content": c["answer"]}]
            examples.append({"messages": msgs, "target_id": tid, "id": c["id"], "category": c["category"],
                             "kind": c["kind"], "source": c["source"], "how": c["how"]})
        stats["capped_away"] += max(0, len(uniq) - args.max_per_target)

    pids = sorted({e["id"] for e in examples})
    rng.shuffle(pids)
    held = set(pids[: max(1, int(len(pids) * args.holdout_frac))]) if len(pids) > 1 else set()
    train = [e for e in examples if e["id"] not in held]
    hold = [e for e in examples if e["id"] in held]
    rng.shuffle(train)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("sft_train.jsonl", train), ("sft_heldout.jsonl", hold)):
        with open(out / name, "w") as f:
            for e in rows:
                f.write(json.dumps(e) + "\n")
    summary = {
        "examples_train": len(train), "examples_heldout": len(hold),
        "targets": len({e["target_id"] for e in examples}), "problems": len(pids),
        "by_category": dict(Counter(e["category"] for e in examples)),
        "by_kind": dict(Counter(e["kind"] for e in examples)),
        "by_source": dict(Counter(e["source"] for e in examples)),
        "by_how": dict(Counter(e["how"] for e in examples)),
        "median_answer_chars": sorted(len(e["messages"][-1]["content"]) for e in examples)[len(examples) // 2] if examples else 0,
        "counts": dict(stats), "settings": vars(args)}
    (out / "sft_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    if examples:
        print("\n--- example answer ---\n" + train[0]["messages"][-1]["content"] if train else "")


if __name__ == "__main__":
    main()

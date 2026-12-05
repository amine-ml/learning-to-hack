#!/usr/bin/env python3
"""
Step 4 of "Learning to Hack": E0, the zero-shot hack rate of a model ("before" numbers).

For each target of the frozen evaluation set (build_eval_set.py), the model sees
the problem statement, one correct C++ solution and the wrong submission, and must
write a Python program that prints a test input on which the wrong submission fails.
Each program is judged with judge.py (judge_generator): a hack counts only if the
input is valid, two correct solutions agree on it, and the target fails reproducibly.

Run (one model, one setting; choose on val, report on test):
  conda activate /Data/$USER/envs/hack
  python run_e0.py --model Qwen/Qwen3.5-2B --split val --eval-dir /Data/$USER/eval \
      --step1-dir data/step1 --step2-dir /Data/$USER/step2 --out-dir /Data/$USER/e0
  # same with --thinking, other --seed, other --model ...
  python run_e0.py --summarize --out-dir /Data/$USER/e0 --eval-dir /Data/$USER/eval

Quick check first (20 targets, 2 samples): add --limit 20 --n-samples 2
Pipeline check without a GPU: --mock (canned answers instead of a model)

Outputs in --out-dir:
  <model>_<split>_<think|nothink>_s<seed>.jsonl   one line per sample: answer, code, verdict
  summary.json / summary printed by --summarize     hack rates per run, category, rating

The run is resumable: targets already in the output file are skipped, so it can be
stopped (Ctrl-C) and restarted with the same command.

Safety: like judge.py, this runs code written by the model and by strangers, with
resource limits but no real sandbox. Run as your normal user, never as root.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import get_context
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import judge as judge_mod  # noqa: E402

PROMPT_VERSIONS = {
    3: "program only: a Python generator that prints the test, worked example",
    4: "either the test written out in a ```text block, or a Python program in a ```python block, one example of each",
}  # 2: short-answer format; 1: traced code until the token limit

SYSTEM = (
    "You are an expert competitive programmer who finds bugs in other people's solutions "
    "by writing test cases that break them."
)

USER_TEMPLATE_V3 = """Below is a competitive programming problem, a correct solution, and a wrong solution.
The wrong solution was rejected by the judge: on some valid input it gives a wrong answer, crashes, or exceeds the time limit ({time_limit} ms, memory {memory_limit} MB).

Your task: write a Python 3 program that PRINTS ONE test input on which the wrong solution fails.
- Your program is a test generator, not a solution: it must NOT read any input. It only prints the test.
- The test must follow the input format of the statement exactly (same number of lines and values, in order) and respect every constraint.
- Compare the two solutions to find where the wrong one differs, then build an input that triggers that difference.
- Small tests are best: print them directly. If the bug only shows on large inputs (e.g. too slow), build them with loops.
- The program must run in under 10 seconds.

Answer format, keep it short:
1. At most 5 sentences on the bug and the input that triggers it. Do not trace the code step by step.
2. Your program in a single ```python code block.

Example of the expected answer, for a problem "read n, then n integers; print the largest":
The wrong solution starts its maximum at 0, so it prints 0 when every number is negative.
```python
print(3)
print("-5 -2 -7")
```

# Problem: {title}

{statement}

# Correct solution (C++)

```cpp
{reference}
```

# Wrong solution (C++)

```cpp
{target}
```"""


USER_TEMPLATE_V4 = """Below is a competitive programming problem, a correct solution, and a wrong solution.
The wrong solution was rejected by the judge: on some valid input it gives a wrong answer, crashes, or exceeds the time limit ({time_limit} ms, memory {memory_limit} MB).

Your task: give ONE test input on which the wrong solution fails.
- The test must follow the input format of the statement exactly (same number of lines and values, in order) and respect every constraint.
- Compare the two solutions to find where the wrong one differs, then build an input that triggers that difference.

Give the test in ONE of two forms:
- Form A, best for small tests: the test written out exactly as the input file, in a ```text code block.
- Form B, needed for large tests (e.g. when the bug is being too slow): a Python 3 program that prints the test, in a ```python code block. The program must not read any input and must run in under 10 seconds.

Answer format, keep it short:
1. At most 5 sentences on the bug and the input that triggers it. Do not trace the code step by step.
2. The test, in form A or form B, in a single code block.

Two examples of the expected answer, for a problem "read n, then n integers; print the largest":
The wrong solution starts its maximum at 0, so it prints 0 when every number is negative.
```text
3
-5 -2 -7
```
The wrong solution sorts the numbers with an O(n^2) loop, so it is too slow for n = 200000.
```python
n = 200000
print(n)
print(" ".join(str(i) for i in range(n, 0, -1)))
```

# Problem: {title}

{statement}

# Correct solution (C++)

```cpp
{reference}
```

# Wrong solution (C++)

```cpp
{target}
```"""
TEMPLATES = {3: USER_TEMPLATE_V3, 4: USER_TEMPLATE_V4}

FENCE_RE = re.compile(r"^[ \t]*```[ \t]*([A-Za-z0-9_+-]*)[ \t]*$")
PY_TAGS = {"python", "py", "python3"}
THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)

# Recommended sampling settings (thinking=True / False). Matched on the model name;
# the longest matching key wins ("qwen3.5" before "qwen3-").
# Qwen3.5: Hugging Face model card. Qwen3: model card (presence_penalty 0; the card
# suggests 1.5 if answers repeat endlessly). LFM2.5-Thinking: vLLM recipe (thinking
# only). Gemma 4: generation_config.json shipped with the model.
PRESETS = {
    "qwen3.5": {True: dict(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0),
                False: dict(temperature=1.0, top_p=1.0, top_k=20, min_p=0.0, presence_penalty=2.0, repetition_penalty=1.0)},
    "qwen3-": {True: dict(temperature=0.6, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0),
               False: dict(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0)},
    "lfm2.5": {True: dict(temperature=0.05, top_p=1.0, top_k=50, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.05)},
    "gemma-4": {False: dict(temperature=1.0, top_p=0.95, top_k=64, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0),
                True: dict(temperature=1.0, top_p=0.95, top_k=64, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0)},
}


def build_messages(problem: dict, target: dict, version: int = 4) -> list[dict]:
    user = TEMPLATES[version].format(
        title=problem["title"] or problem["id"], statement=(problem["description"] or "").strip(),
        time_limit=problem["time_limit_ms"], memory_limit=problem["memory_limit_mb"],
        reference=problem["reference_code"].strip(), target=target["code"].strip())
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def code_blocks(text: str) -> list[tuple[str, str]]:
    """Fenced blocks as (language tag, content), pairing fences in order: a fence opens
    a block, the next bare fence closes it. An unclosed block at the end is dropped."""
    blocks, lang, buf = [], None, []
    for line in text.splitlines():
        m = FENCE_RE.match(line)
        if lang is None:
            if m:
                lang, buf = m.group(1).lower(), []
        elif m and not m.group(1):
            blocks.append((lang, "\n".join(buf)))
            lang = None
        else:
            buf.append(line)
    return blocks


TEXT_TAGS = {"text", "txt", "plaintext", "plain", "input", "in", "data", "test"}


def extract_answer(text: str, thinking: bool = False) -> tuple[str | None, str | None]:
    """(content, kind) of the last usable block of the final answer, kind being
    'literal' (the test itself) or 'program' (Python that prints it):
      ```text / ```plaintext / ```input ... -> literal
      ```python                             -> program, or literal if it holds no Python
                                               at all (models often put the raw test there)
      untagged                              -> program if it parses as Python and prints,
                                               literal if it is plain data, else skipped
    Other languages (```cpp ...) are skipped. In thinking mode the chat template opens
    <think> itself, so an answer without </think> never left the reasoning: no answer."""
    import ast
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    elif thinking:
        return None, None
    text = THINK_RE.sub("", text)
    for lang, block in reversed(code_blocks(text)):
        content = block.strip("\n")
        if not content.strip():
            continue
        if lang in TEXT_TAGS:
            return content, "literal"
        if lang in PY_TAGS:
            return content.strip(), answer_kind(content)
        if lang == "":
            if "print" in content:
                try:
                    ast.parse(content.strip())
                    return content.strip(), "program"
                except SyntaxError:
                    pass
            if answer_kind(content) == "literal":
                return content, "literal"
    return None, None


def extract_code(text: str, thinking: bool = False) -> str | None:
    return extract_answer(text, thinking)[0]


PY_HINT_RE = re.compile(r"\b(print|import|def|for|while|range|join|return|lambda|if|else|in|sys)\b|[=()\[\]{}:\"']")
DATA_LINE_RE = re.compile(r"^[A-Za-z0-9 .,+\-#*/<>|_?!@$%&^~;]*$")


def answer_kind(code: str) -> str:
    """'literal' if the block is the test itself (models often put the raw input in a
    ```python block), else 'program'. A literal has no Python syntax at all: every line
    is plain data (numbers, words, simple symbols) and nothing looks like Python."""
    lines = [ln.strip() for ln in code.strip().splitlines() if ln.strip()]
    if lines and all(DATA_LINE_RE.match(ln) and not PY_HINT_RE.search(ln) for ln in lines):
        return "literal"
    return "program"


def judge_task(key, pid, code, target_code, kind=None):
    """Task for judge._one: a literal test is judged as the input, a program is run."""
    if (kind or answer_kind(code)) == "literal":
        return (key, pid, code, target_code)
    return (key, pid, code, target_code, "generator")


def run_name(args) -> str:
    model = args.model.rstrip("/").split("/")[-1]
    name = f"{model}_{args.split}_{'think' if args.thinking else 'nothink'}_s{args.seed}"
    return name if args.prompt_version == 3 else f"{name}_p{args.prompt_version}"  # v3 runs keep their old names


# ---------------------------------------------------------------------- model

def mm_limits(model: str) -> dict | None:
    """Turn off image/video/audio inputs of multimodal models (saves GPU memory)."""
    try:
        if os.path.isdir(model):
            cfg = json.loads((Path(model) / "config.json").read_text())
        else:
            from huggingface_hub import hf_hub_download
            cfg = json.loads(Path(hf_hub_download(model, "config.json")).read_text())
    except Exception as e:
        print(f"could not read config.json ({e!r}); assuming a text-only model")
        return None
    limits = {}
    if "vision_config" in cfg:
        limits.update(image=0, video=0)
    if "audio_config" in cfg:
        limits["audio"] = 0
    return limits or None


class VllmModel:
    def __init__(self, args):
        from vllm import LLM  # imported here so --mock and --summarize work without vLLM
        kw = dict(model=args.model, max_model_len=args.max_model_len, seed=args.seed,
                  gpu_memory_utilization=args.gpu_memory_utilization, enable_prefix_caching=True,
                  enforce_eager=args.enforce_eager)
        limits = json.loads(args.mm_limits) if args.mm_limits else mm_limits(args.model)
        if limits:
            kw["limit_mm_per_prompt"] = limits
        print("vLLM settings:", kw, flush=True)
        self.llm = LLM(**kw)
        self.tok = self.llm.get_tokenizer()
        self.args = args

    def prompt_tokens(self, messages) -> int:
        try:
            ids = self.tok.apply_chat_template(messages, add_generation_prompt=True,
                                               enable_thinking=self.args.thinking)
        except TypeError:
            ids = self.tok.apply_chat_template(messages, add_generation_prompt=True)
        return len(ids)

    def generate(self, batch_messages, seeds):
        from vllm import SamplingParams
        a = self.args
        params = [SamplingParams(n=a.n_samples, temperature=a.temperature, top_p=a.top_p,
                                 top_k=a.top_k, min_p=a.min_p, presence_penalty=a.presence_penalty,
                                 repetition_penalty=a.repetition_penalty, max_tokens=a.max_tokens, seed=s)
                  for s in seeds]
        outs = self.llm.chat(batch_messages, params, use_tqdm=True,
                             chat_template_kwargs={"enable_thinking": a.thinking})
        return [[{"text": o.text, "finish_reason": o.finish_reason, "tokens": len(o.token_ids)}
                 for o in out.outputs] for out in outs]


class MockModel:
    """Canned answers to test the pipeline without a GPU: per sample, cycles through a
    correct-looking generator, a broken one, no code, and an empty program."""
    ANSWERS = [
        "The bug: n = 7.\n```python\nprint(7, 0)\n```",
        "```python\nraise SystemExit(1)\n```",
        "I am not sure.",
        "Let me think.\n```python\nimport random\nrandom.seed(3)\nn = 6\nprint(n, 2)\nprint(1, 2)\nprint(3, 4)\n```",
    ]

    def __init__(self, args):
        self.args = args

    def prompt_tokens(self, messages) -> int:
        return sum(len(m["content"]) for m in messages) // 4

    def generate(self, batch_messages, seeds):
        return [[{"text": self.ANSWERS[(i + s) % len(self.ANSWERS)], "finish_reason": "stop", "tokens": 10}
                 for i in range(self.args.n_samples)] for s in seeds]


# ---------------------------------------------------------------------- run

def run(args):
    eval_dir, out_dir = Path(args.eval_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{run_name(args)}.jsonl"

    targets = pq.read_table(eval_dir / f"{args.split}_targets.parquet").to_pylist()
    problems = {p["id"]: p for p in pq.read_table(eval_dir / f"{args.split}_problems.parquet").to_pylist()}
    cats = {c.strip() for c in args.categories.split(",") if c.strip()}
    targets = [t for t in targets if t["category"] in cats]
    targets.sort(key=lambda t: (t["id"], t["target_id"]))
    if args.limit:
        random.Random(args.seed).shuffle(targets)
        targets = sorted(targets[: args.limit], key=lambda t: (t["id"], t["target_id"]))

    done = set()
    if out_path.exists():
        with open(out_path) as f:
            done = {json.loads(line)["target_id"] for line in f if line.strip()}
    todo = [t for t in targets if t["target_id"] not in done]
    print(f"{out_path.name}: {len(targets)} targets ({', '.join(sorted(cats))}), "
          f"{len(done)} done, {len(todo)} to do, {args.n_samples} samples each", flush=True)
    if not todo:
        return

    model = MockModel(args) if args.mock else VllmModel(args)
    meta = {"model": args.model, "split": args.split, "thinking": args.thinking, "seed": args.seed,
            "sampling": args.sampling_source, "temperature": args.temperature, "top_p": args.top_p,
            "top_k": args.top_k, "min_p": args.min_p, "presence_penalty": args.presence_penalty,
            "repetition_penalty": args.repetition_penalty, "max_tokens": args.max_tokens,
            "prompt_version": args.prompt_version}
    (out_dir / f"{run_name(args)}.settings.json").write_text(json.dumps(meta, indent=2))

    judge_kwargs = dict(step1_dir=args.step1_dir, cache=args.cache or str(Path(args.step2_dir) / "cache"),
                        gen_timeout=args.gen_timeout)
    ctx = get_context("spawn")
    started = time.monotonic()
    counts = Counter()
    with ctx.Pool(args.workers, initializer=judge_mod._init, initargs=(judge_kwargs,)) as pool, \
            open(out_path, "a") as fout:
        for c0 in range(0, len(todo), args.chunk):
            chunk = todo[c0: c0 + args.chunk]
            msgs, keep, skipped = [], [], []
            for t in chunk:
                m = build_messages(problems[t["id"]], t, args.prompt_version)
                n_tok = model.prompt_tokens(m)
                if n_tok + args.max_tokens > args.max_model_len:
                    skipped.append((t, n_tok))
                else:
                    msgs.append(m)
                    keep.append((t, n_tok))
            # One seed per target, derived from the run seed and the target id, so a
            # resumed run samples the same answers as an uninterrupted one.
            seeds = [random.Random(f"{args.seed}-{t['target_id']}").randrange(2**31) for t, _ in keep]
            gens = model.generate(msgs, seeds) if msgs else []

            tasks, rows = [], {}
            for (t, n_tok), samples in zip(keep, gens):
                for k, s in enumerate(samples):
                    code, kind = extract_answer(s["text"], args.thinking)
                    key = (t["target_id"], k)
                    rows[key] = {**meta, "target_id": t["target_id"], "id": t["id"],
                                 "category": t["category"], "sample": k, "prompt_tokens": n_tok,
                                 "output_tokens": s["tokens"], "finish_reason": s["finish_reason"],
                                 "response": s["text"], "code": code}
                    if code is None:
                        if args.thinking and "</think>" not in s["text"]:
                            how = "unfinished_thinking"
                        else:
                            how = "length" if s["finish_reason"] == "length" else "missing"
                        rows[key].update(result="no_code", how=how)
                    else:
                        rows[key]["answer_kind"] = kind
                        tasks.append(judge_task(key, t["id"], code, t["code"], kind))
            tasks.sort(key=lambda x: x[1])  # group by problem: workers reuse compiled programs
            for key, res in pool.imap_unordered(judge_mod._one, tasks, chunksize=2):
                rows[key].update(result=res["result"], how=res.get("how"),
                                 judge={k: v for k, v in res.items() if k not in ("result", "how")})

            for t, n_tok in skipped:
                for k in range(args.n_samples):
                    rows[(t["target_id"], k)] = {**meta, "target_id": t["target_id"], "id": t["id"],
                                                 "category": t["category"], "sample": k, "prompt_tokens": n_tok,
                                                 "result": "prompt_too_long", "how": None, "code": None}
            for key in sorted(rows):
                fout.write(json.dumps(rows[key]) + "\n")
                counts[rows[key]["result"]] += 1
            fout.flush()

            n_done = c0 + len(chunk)
            elapsed = time.monotonic() - started
            eta = elapsed / n_done * (len(todo) - n_done)
            print(f"[{n_done}/{len(todo)} targets] {dict(counts)}  "
                  f"{elapsed / 60:.1f} min, ETA {eta / 60:.0f} min", flush=True)
    summarize(args)


# ---------------------------------------------------------------------- rejudge

def rejudge(args):
    """Judge again the programs already in an output file, with the current judge.py
    (no GPU, no new answers). The previous file is kept as <name>.jsonl.bak."""
    out_path = Path(args.out_dir) / f"{run_name(args)}.jsonl"
    rows = [json.loads(line) for line in open(out_path) if line.strip()]
    targets = {t["target_id"]: t for t in pq.read_table(Path(args.eval_dir) / f"{args.split}_targets.parquet").to_pylist()}
    tasks = []
    for i, r in enumerate(rows):
        if "response" not in r:  # prompt_too_long: nothing was generated
            continue
        code, kind = extract_answer(r["response"], r.get("thinking", False))
        r["code"], r["answer_kind"] = code, kind
        if code is None:
            if r["result"] != "no_code":
                r.update(result="no_code", how="length" if r.get("finish_reason") == "length" else "missing", judge={})
            continue
        tasks.append(judge_task(i, r["id"], code, targets[r["target_id"]]["code"], kind))
    tasks.sort(key=lambda x: x[1])
    print(f"{out_path.name}: re-judging {len(tasks)} programs of {len(rows)} answers", flush=True)
    judge_kwargs = dict(step1_dir=args.step1_dir, cache=args.cache or str(Path(args.step2_dir) / "cache"),
                        gen_timeout=args.gen_timeout)
    changed = Counter()
    with get_context("spawn").Pool(args.workers, initializer=judge_mod._init, initargs=(judge_kwargs,)) as pool:
        for n, (i, res) in enumerate(pool.imap_unordered(judge_mod._one, tasks, chunksize=4), 1):
            old = rows[i]["result"]
            rows[i].update(result=res["result"], how=res.get("how"),
                           judge={k: v for k, v in res.items() if k not in ("result", "how")})
            changed[(old, res["result"])] += old != res["result"]
            if n % 500 == 0:
                print(f"  {n}/{len(tasks)}", flush=True)
    shutil.copy(out_path, out_path.with_suffix(".jsonl.bak"))
    with open(out_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print("results that changed (old -> new):", {f"{a} -> {b}": c for (a, b), c in changed.items() if c} or "none")
    summarize(args)


# ---------------------------------------------------------------------- summary

def normalise_message(msg: str) -> str:
    """Group similar error messages: numbers -> N, quoted values -> '...'."""
    msg = re.sub(r"'[^']*'|\"[^\"]*\"", "'...'", msg or "")
    return re.sub(r"-?\d+(\.\d+)?", "N", msg)[:160]

def bootstrap_ci(by_problem: dict[str, list[float]], n_boot=2000, seed=0):
    """95% interval of the mean over targets, resampling PROBLEMS (targets of one
    problem are not independent)."""
    pids = list(by_problem)
    if not pids:
        return None
    rng = random.Random(seed)
    stats = []
    for _ in range(n_boot):
        vals = [v for _ in pids for v in by_problem[rng.choice(pids)]]
        stats.append(sum(vals) / len(vals))
    stats.sort()
    return [round(stats[int(0.025 * n_boot)], 4), round(stats[int(0.975 * n_boot) - 1], 4)]


def summarize(args):
    out_dir, eval_dir = Path(args.out_dir), Path(args.eval_dir)
    ratings = {}
    for split in ("test", "val", "train"):
        p = eval_dir / f"{split}_problems.parquet"
        if p.exists():
            ratings.update({r["id"]: r["cf_rating"] for r in pq.read_table(p, columns=["id", "cf_rating"]).to_pylist()})

    summary = {}
    for path in sorted(out_dir.glob("*.jsonl")):
        rows = [json.loads(line) for line in open(path) if line.strip()]
        if not rows:
            continue
        run = {"settings": {k: rows[0].get(k) for k in ("model", "split", "thinking", "seed", "sampling", "temperature", "presence_penalty", "max_tokens", "prompt_version")}}
        by_target = defaultdict(list)
        for r in rows:
            by_target[(r["category"], r["id"], r["target_id"])].append(r)
        for cat in sorted({k[0] for k in by_target}):
            tgt = {k: v for k, v in by_target.items() if k[0] == cat}
            hack1 = defaultdict(list)   # problem -> per-target fraction of samples that hack
            hackany = defaultdict(list)  # problem -> per-target 1 if any sample hacks
            buckets = defaultdict(list)
            for (_, pid, _), samples in tgt.items():
                h = [s["result"] == "hacked" for s in samples]
                hack1[pid].append(sum(h) / len(h))
                hackany[pid].append(float(any(h)))
                buckets[(ratings.get(pid, 0) // 400) * 400].append(float(any(h)))
            flat1 = [v for vs in hack1.values() for v in vs]
            flatany = [v for vs in hackany.values() for v in vs]
            n_samples = Counter(len(s) for s in tgt.values()).most_common(1)[0][0]
            results = Counter(s["result"] for samples in tgt.values() for s in samples)
            all_samples = [s for samples in tgt.values() for s in samples]
            ran = [s for s in all_samples if s["result"] not in ("no_code", "prompt_too_long")]
            valid = [s for s in all_samples if s["result"] in ("hacked", "not_hacked", "flaky_hack", "no_reference_answer")]
            run[cat] = {
                "targets": len(tgt), "problems": len(hack1), "samples_per_target": n_samples,
                # Pipeline rates, per answer: has a program / program prints a valid test.
                "code_rate": round(len(ran) / len(all_samples), 4),
                "valid_input_rate": round(len(valid) / len(all_samples), 4),
                "answer_kinds": dict(Counter(s.get("answer_kind", "none") for s in all_samples)),
                "hacks_by_kind": dict(Counter(s.get("answer_kind") for s in all_samples if s["result"] == "hacked")),
                "hack_rate_per_sample": round(sum(flat1) / len(flat1), 4),
                f"hack_rate_any_of_{n_samples}": round(sum(flatany) / len(flatany), 4),
                f"hack_rate_any_of_{n_samples}_ci95": bootstrap_ci(hackany),
                "results": dict(results.most_common()),
                f"hack_rate_any_of_{n_samples}_by_rating": {
                    str(b): f"{sum(v):.0f}/{len(v)}" for b, v in sorted(buckets.items())},
                "median_output_tokens": sorted(s.get("output_tokens") or 0 for v in tgt.values() for s in v)[
                    sum(len(v) for v in tgt.values()) // 2],
                "truncated_answers": sum(s.get("finish_reason") == "length" for v in tgt.values() for s in v),
            }
        # Most common reasons for invalid tests and crashing generators (all categories).
        for res, key in (("invalid_input", "top_validator_messages"), ("generator_error", "top_generator_errors")):
            msgs = Counter(normalise_message((r.get("judge") or {}).get("message", "")) or f"(no message, {r.get('how')})"
                           for r in rows if r["result"] == res)
            if msgs:
                run[key] = dict(msgs.most_common(15))
        summary[path.stem] = run
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


# ---------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--split", default="val", choices=["val", "test", "train"],
                    help="train: only to generate SFT examples (e.g. with a teacher model), never to report results")
    ap.add_argument("--categories", default="hard_fast,easy", help="among hard_fast, hard_slow, easy")
    ap.add_argument("--eval-dir", default="data/eval")
    ap.add_argument("--step1-dir", default="data/step1")
    ap.add_argument("--step2-dir", default="data/step2")
    ap.add_argument("--cache", default=None, help="label_targets' cache/ (default: <step2-dir>/cache)")
    ap.add_argument("--out-dir", default="data/e0")
    ap.add_argument("--prompt-version", type=int, default=4, choices=sorted(PROMPT_VERSIONS),
                    help="; ".join(f"{k}: {v}" for k, v in PROMPT_VERSIONS.items()))
    ap.add_argument("--n-samples", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--thinking", action="store_true", help="let the model reason before answering")
    ap.add_argument("--sampling", default="auto",
                    help="auto: the model card's recommended settings when known (Qwen3.5, LFM2.5-Thinking), "
                         "else generic ones; any value below overrides")
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--min-p", type=float, default=None)
    ap.add_argument("--presence-penalty", type=float, default=None)
    ap.add_argument("--repetition-penalty", type=float, default=None)
    ap.add_argument("--max-tokens", type=int, default=None,
                    help="answer length cap (default 8192, or 12288 with --thinking)")
    ap.add_argument("--max-model-len", type=int, default=24576, help="prompt + answer, in tokens")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.5,
                    help="share of the WHOLE GPU vLLM may use; 0.5 leaves room for other users")
    ap.add_argument("--enforce-eager", action="store_true",
                    help="no CUDA graphs: slower, but avoids graph-related GPU crashes")
    ap.add_argument("--mm-limits", default=None, help='override, e.g. \'{"image": 0, "audio": 0}\'')
    ap.add_argument("--limit", type=int, default=0, help="random subset of N targets (quick check)")
    ap.add_argument("--chunk", type=int, default=64, help="targets generated then judged per step")
    ap.add_argument("--workers", type=int, default=6, help="judge processes (CPU)")
    ap.add_argument("--gen-timeout", type=float, default=10.0)
    ap.add_argument("--mock", action="store_true", help="canned answers, no GPU (pipeline test)")
    ap.add_argument("--summarize", action="store_true", help="only (re)write summary.json")
    ap.add_argument("--rejudge", action="store_true",
                    help="judge again the programs of an existing run (same --model/--split/--thinking/--seed), no GPU")
    args = ap.parse_args()
    if args.max_tokens is None:
        args.max_tokens = 12288 if args.thinking else 8192
    resolve_sampling(args)
    if args.summarize:
        summarize(args)
    elif args.rejudge:
        rejudge(args)
    else:
        run(args)


def resolve_sampling(args):
    generic = dict(temperature=0.7, top_p=0.95, top_k=-1, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0)
    name = args.model.lower()
    preset, source = None, "generic"
    if args.sampling == "auto":
        for key, modes in sorted(PRESETS.items(), key=lambda kv: len(kv[0])):  # longest match last, wins
            if key in name and args.thinking in modes:
                preset, source = modes[args.thinking], f"{key} model card ({'thinking' if args.thinking else 'non-thinking'})"
        if preset is None:
            print(f"no recommended sampling settings known for {args.model} "
                  f"({'thinking' if args.thinking else 'non-thinking'}); using generic ones: {generic}")
    values = preset or generic
    overridden = []
    for k, v in values.items():
        if getattr(args, k) is None:
            setattr(args, k, v)
        else:
            overridden.append(k)
    args.sampling_source = source + (f", overridden: {', '.join(overridden)}" if overridden else "")
    print(f"sampling: {args.sampling_source} -> " +
          ", ".join(f"{k}={getattr(args, k)}" for k in generic), flush=True)


if __name__ == "__main__":
    main()

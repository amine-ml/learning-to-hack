"""Prompt lengths (tokens) of the DAPO training targets, to choose --max-prompt-tokens.

Prints, for hard and easy train targets: median, 95th and 99th percentiles, maximum, and how
many prompts exceed 5,000 / 6,000 / 8,000 tokens. CPU only, about a minute.
  /Data/mohamed.khalil/envs/hack/bin/python measure_prompts.py
"""
import pyarrow.parquet as pq
from transformers import AutoTokenizer

import run_e0

D = "/Data/mohamed.khalil"
tok = AutoTokenizer.from_pretrained(f"{D}/sft_run1/Qwen3.5-2B-sft1-ep2")
targets = pq.read_table(f"{D}/train_set/train_targets.parquet").to_pylist()
problems = {p["id"]: p for p in pq.read_table(f"{D}/train_set/train_problems.parquet").to_pylist()}
lengths = {"hard_fast": [], "easy": []}
for t in targets:
    if t["category"] in lengths:
        text = tok.apply_chat_template(run_e0.build_messages(problems[t["id"]], t, 4), tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
        lengths[t["category"]].append(len(tok(text, add_special_tokens=False)["input_ids"]))
for cat, v in lengths.items():
    v.sort()
    n = len(v)
    over = {k: sum(x > k for x in v) for k in (5000, 6000, 8000)}
    print(f"{cat:9} n={n}  median {v[n // 2]}  p95 {v[int(.95 * n)]}  p99 {v[int(.99 * n)]}  max {v[-1]}  | "
          + "  ".join(f"over {k}: {c} ({c / n:.1%})" for k, c in over.items()))

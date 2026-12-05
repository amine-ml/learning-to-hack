#!/usr/bin/env python3
"""
Memory test before choosing the model: does LoRA training fit on the GPU?

Loads a model in bf16, adds LoRA adapters to the language model's attention and MLP
layers (not to the image/audio parts), turns on gradient checkpointing, and runs a
few real training steps (forward + backward + AdamW) on one sequence of each length.
Like DAPO, the loss uses only the last --completion tokens (the answer), so only
their logits are computed. No reference model: DAPO has no KL term.

It prints, per sequence length, the peak GPU memory used by training. The GPU
is shared, so the numbers come from PyTorch's own counters (this process only).

Run (inside tmux, in the hack environment; peft needed: uv pip install peft):
  python mem_test.py --model google/gemma-4-E2B-it
  python mem_test.py --model Qwen/Qwen3-1.7B
Results are also saved to mem_test_<model>.json.

Training needs this peak PLUS vLLM's share if generation runs on the same GPU
(vLLM's own weights + KV cache). vLLM's weight size is in e0.log:
  grep "Model loading took" /Data/$USER/e0.log
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path

import torch

PROJ = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
NOT_TEXT = ("vision", "audio", "visual", "image", "multi_modal_projector", "embed_vision", "embed_audio")


def gib(x: float) -> float:
    return round(x / 2**30, 2)


def component(name: str) -> str:
    n = name.lower()
    if any(k in n for k in ("vision", "visual", "image", "embed_vision")):
        return "vision"
    if "audio" in n:
        return "audio"
    if "per_layer" in n:
        return "per-layer embeddings"
    if "embed_tokens" in n:
        return "token embeddings"
    if "lm_head" in n:
        return "lm_head"
    return "transformer layers"


def load(args):
    from transformers import AutoModelForCausalLM
    if args.tiny:  # CPU test of the script's logic, no download
        from transformers import AutoConfig
        cfg = AutoConfig.for_model(args.tiny, vocab_size=1024, hidden_size=64, intermediate_size=128,
                                   num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                                   head_dim=16, max_position_embeddings=8192)
        if hasattr(cfg, "hidden_size_per_layer_input"):
            cfg.hidden_size_per_layer_input, cfg.vocab_size_per_layer_input = 8, 1024
        return AutoModelForCausalLM.from_config(cfg).to(torch.bfloat16)
    try:
        return AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                    attn_implementation=args.attn, device_map=args.device)
    except ValueError as e:
        if "does not support an attention implementation" not in str(e):
            raise
        # Multimodal models (e.g. Gemma 4): the audio/image parts may not support the
        # requested attention. Keep it for the language model, use eager elsewhere
        # (those parts are not used for text, so this changes nothing for memory).
        from transformers import AutoConfig
        subs = list(AutoConfig.from_pretrained(args.model).sub_configs)
        attn = {"": args.attn, **{k: (args.attn if k == "text_config" else "eager") for k in subs}}
        print(f"attention: {args.attn} unsupported by a sub-model, using {attn}")
        args.attn = attn
        return AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                    attn_implementation=attn, device_map=args.device)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="google/gemma-4-E2B-it")
    ap.add_argument("--lengths", default="2048,4096,8192", help="total tokens per sequence (prompt + answer)")
    ap.add_argument("--completion", type=int, default=1024, help="answer tokens that get a loss")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--steps", type=int, default=3, help="training steps per length (the first allocates AdamW)")
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--all-linear", action="store_true",
                    help="LoRA on every linear layer of the language model, not only q/k/v/o/gate/up/down")
    ap.add_argument("--no-checkpointing", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tiny", default=None, help="CPU logic test: tiny random model of this type, e.g. gemma4_text")
    args = ap.parse_args()
    if args.tiny:
        args.device = "cpu"
    cuda = args.device == "cuda"
    from peft import LoraConfig, get_peft_model

    def mem():
        return gib(torch.cuda.memory_allocated()) if cuda else None

    report = {"model": args.model, "settings": vars(args)}
    if cuda:
        free, total = torch.cuda.mem_get_info()
        report["gpu"] = {"name": torch.cuda.get_device_name(0), "total_gib": gib(total),
                         "free_at_start_gib": gib(free), "used_by_others_at_start_gib": gib(total - free)}
        print(f"GPU {report['gpu']['name']}: {gib(total)} GiB total, {gib(free)} GiB free at start")

    t0 = time.monotonic()
    model = load(args)
    print(f"loaded in {time.monotonic() - t0:.0f} s")
    params = Counter()
    for n, p in model.named_parameters():
        params[component(n)] += p.numel()
    report["parameters_millions"] = {k: round(v / 1e6) for k, v in params.most_common()}
    report["parameters_total_millions"] = round(sum(params.values()) / 1e6)
    report["memory_after_load_gib"] = mem()
    print("parameters (millions):", report["parameters_millions"], "total", report["parameters_total_millions"])
    print("GPU memory after loading:", report["memory_after_load_gib"], "GiB")

    linear = {n for n, m in model.named_modules()
              if isinstance(m, torch.nn.Linear) and not any(k in n.lower() for k in NOT_TEXT) and "lm_head" not in n}
    if args.all_linear:  # every linear layer of the language model (e.g. Qwen3.5's linear-attention projections)
        targets = sorted(linear)
    else:
        targets = sorted(n for n in linear if n.split(".")[-1] in PROJ)
    left_out = Counter(n.split(".")[-1] for n in linear - set(targets))
    if left_out:
        print("linear layers WITHOUT LoRA (use --all-linear to include them):", dict(left_out))
    report["lora_left_out"] = dict(left_out)
    if not targets:
        raise SystemExit("no LoRA target layers found; module names: " +
                         ", ".join(sorted({n.split('.')[-1] for n, _ in model.named_modules()})[:60]))
    lora = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.0, target_modules=targets,
                      task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    report["lora"] = {"layers": len(targets), "trainable_millions": round(trainable / 1e6, 1),
                      "all_linear": args.all_linear}
    print(f"LoRA r={args.lora_r} on {len(targets)} layers: {trainable / 1e6:.1f}M trainable parameters")
    if not args.no_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model.config.use_cache = False
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5)

    vocab = model.get_input_embeddings().weight.shape[0]
    rows = []
    for L in [int(x) for x in args.lengths.split(",")]:
        C = min(args.completion, L - 1)
        row = {"tokens": L, "completion_tokens": C}
        if cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        try:
            times = []
            for _ in range(args.steps):
                ids = torch.randint(10, vocab - 10, (1, L), device=args.device)
                start = time.monotonic()
                try:
                    out = model(input_ids=ids, logits_to_keep=C + 1)
                    row["logits_for_answer_only"] = True
                except TypeError:
                    out = model(input_ids=ids)
                    row["logits_for_answer_only"] = False
                logits = out.logits[:, -(C + 1):-1].float()
                loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), ids[:, -C:].reshape(-1))
                loss.backward()
                opt.step()
                opt.zero_grad(set_to_none=True)
                del out, logits, loss
                if cuda:
                    torch.cuda.synchronize()
                times.append(time.monotonic() - start)
            row.update(status="ok", step_seconds=round(min(times), 2))
            if cuda:
                row.update(peak_allocated_gib=gib(torch.cuda.max_memory_allocated()),
                           peak_reserved_gib=gib(torch.cuda.max_memory_reserved()))
        except torch.cuda.OutOfMemoryError as e:
            row.update(status="OOM", error=str(e).splitlines()[0][:200])
            opt.zero_grad(set_to_none=True)
            if cuda:
                row["peak_reserved_gib"] = gib(torch.cuda.max_memory_reserved())
                torch.cuda.empty_cache()
        rows.append(row)
        print(f"  {L:6} tokens: {row['status']:3}  peak {row.get('peak_reserved_gib')} GiB reserved "
              f"({row.get('peak_allocated_gib')} allocated), {row.get('step_seconds')} s/step", flush=True)
    report["per_length"] = rows

    name = re.sub(r"[^A-Za-z0-9._-]", "_", (args.tiny and f"tiny-{args.tiny}") or args.model.split("/")[-1])
    path = Path(f"mem_test_{name}{'_alllinear' if args.all_linear else ''}.json")
    path.write_text(json.dumps(report, indent=2))
    print(f"\nsaved to {path}")


if __name__ == "__main__":
    main()

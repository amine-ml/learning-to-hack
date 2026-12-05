"""SFT warm-up with LoRA (step 5b).

Trains LoRA adapters on every linear layer of the language model (same setup as
mem_test.py --all-linear) on the examples from build_sft.py. The loss is the usual
next-token cross-entropy on the ANSWER tokens only (prompt tokens are masked), averaged
over the answer tokens of each optimizer batch.

The prompt is rendered exactly as at evaluation: the chat template with
add_generation_prompt=True and enable_thinking=False (run_e0.py's non-thinking mode);
the answer is whatever the template appends after that prompt for the assistant turn,
so it ends with the end-of-turn token: the model learns to stop.

Checkpoints (LoRA adapter only, about 35 MB each) in --out-dir:
  epoch_1/, epoch_2/, ...   end of each epoch (kept; evaluate each on val)
  last/                     rolling checkpoint every --save-every optimizer steps
The run RESUMES from last/ (or the latest epoch) when restarted with the same command,
so a reboot loses at most --save-every steps.

Usage:
  python train_sft.py --data /Data/mohamed.khalil/sft_data --out-dir /Data/mohamed.khalil/sft_run1 \
      --model Qwen/Qwen3.5-2B --epochs 2
CPU logic test: python train_sft.py --data <dir> --out-dir /tmp/x --tiny qwen3 --device cpu
"""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path

import torch

NOT_TEXT = ("vision", "audio", "visual", "image", "multi_modal_projector", "embed_vision", "embed_audio")


def log(msg, path=None):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if path:
        with open(path, "a") as f:
            f.write(line + "\n")


def render(tok, messages):
    """(prompt_ids, answer_ids): prompt as at evaluation, answer = what the template adds."""
    prompt_msgs, answer = messages[:-1], messages[-1]["content"]
    kw = dict(tokenize=False)
    try:
        prompt = tok.apply_chat_template(prompt_msgs, add_generation_prompt=True, enable_thinking=False, **kw)
        full = tok.apply_chat_template(messages, enable_thinking=False, **kw)
    except TypeError:
        prompt = tok.apply_chat_template(prompt_msgs, add_generation_prompt=True, **kw)
        full = tok.apply_chat_template(messages, **kw)
    if full.startswith(prompt) and answer.strip() in full[len(prompt):]:
        completion = full[len(prompt):]
    else:  # template renders past turns differently: answer + end-of-turn token
        completion = answer + (tok.eos_token or "")
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    a_ids = tok(completion, add_special_tokens=False)["input_ids"]
    return p_ids, a_ids, prompt, completion


def load_examples(path, tok, max_len, max_answer):
    rows, skipped = [], 0
    for line in open(path):
        if not line.strip():
            continue
        e = json.loads(line)
        p, a, _, _ = render(tok, e["messages"])
        if len(p) + len(a) > max_len or len(a) > max_answer:
            skipped += 1
            continue
        rows.append({"ids": p + a, "n_answer": len(a), "target_id": e.get("target_id")})
    return rows, skipped


def load_model(args):
    from transformers import AutoModelForCausalLM
    if args.tiny:
        from transformers import AutoConfig
        cfg = AutoConfig.for_model(args.tiny, vocab_size=args.tiny_vocab, hidden_size=64, intermediate_size=128,
                                   num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                                   head_dim=16, max_position_embeddings=8192)
        return AutoModelForCausalLM.from_config(cfg).to(torch.bfloat16).to(args.device)
    return AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                attn_implementation=args.attn, device_map=args.device)


def answer_loss(model, ids, n_answer, device):
    """Sum of cross-entropy over the answer tokens (logits computed for those only)."""
    x = torch.tensor([ids], device=device)
    try:
        out = model(input_ids=x, logits_to_keep=n_answer + 1)
    except TypeError:
        out = model(input_ids=x)
    logits = out.logits[:, -(n_answer + 1):-1].float()
    return torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                             x[:, -n_answer:].reshape(-1), reduction="sum")


def save(model, opt, state, path: Path):
    tmp = path.with_name(path.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    model.save_pretrained(tmp)
    torch.save({"opt": opt.state_dict(), **state}, tmp / "train_state.pt")
    (tmp / "state.json").write_text(json.dumps(state, indent=2))
    if path.exists():
        shutil.rmtree(path)
    tmp.rename(path)  # a checkpoint is either complete or absent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder with sft_train.jsonl and sft_heldout.jsonl")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=16, help="examples per optimizer step (gradient accumulation)")
    ap.add_argument("--warmup", type=int, default=10, help="warm-up optimizer steps")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--max-answer", type=int, default=2048)
    ap.add_argument("--save-every", type=int, default=10, help="optimizer steps between rolling checkpoints")
    ap.add_argument("--log-every", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tiny", default=None, help="CPU logic test: tiny random model of this type")
    ap.add_argument("--tiny-tokenizer", default=None, help="tokenizer folder for --tiny")
    ap.add_argument("--tiny-vocab", type=int, default=1024)
    args = ap.parse_args()

    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from transformers import AutoTokenizer

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    logf = out / "train_log.txt"
    (out / "settings.json").write_text(json.dumps(vars(args), indent=2))
    torch.manual_seed(args.seed)

    tok = AutoTokenizer.from_pretrained(args.tiny_tokenizer or args.model)
    data = Path(args.data)
    train, sk1 = load_examples(data / "sft_train.jsonl", tok, args.max_len, args.max_answer)
    held, sk2 = (load_examples(data / "sft_heldout.jsonl", tok, args.max_len, args.max_answer)
                 if (data / "sft_heldout.jsonl").exists() else ([], 0))
    log(f"examples: {len(train)} train, {len(held)} held-out; skipped as too long: {sk1 + sk2}", logf)
    if not train:
        raise SystemExit("no training examples")
    first = json.loads(open(data / "sft_train.jsonl").readline())
    _, _, prompt, completion = render(tok, first["messages"])
    log("check, end of prompt: " + repr(prompt[-120:]), logf)
    log("check, trained answer: " + repr(completion[:400]), logf)

    model = load_model(args)
    targets = sorted({n for n, m in model.named_modules()
                      if isinstance(m, torch.nn.Linear) and "lm_head" not in n
                      and not any(k in n.lower() for k in NOT_TEXT)})
    model = get_peft_model(model, LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r,
                                             lora_dropout=args.lora_dropout, target_modules=targets,
                                             task_type="CAUSAL_LM"))
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"LoRA r={args.lora_r} on {len(targets)} layers: {n_train / 1e6:.1f}M trainable", logf)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(train) / args.batch)
    total = steps_per_epoch * args.epochs

    def lr_at(step):  # linear warm-up, cosine decay to 10%
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        prog = (step - args.warmup) / max(1, total - args.warmup)
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, prog))))

    # Resume: rolling checkpoint if newer than the last finished epoch.
    state = {"epoch": 0, "step_in_epoch": 0, "global_step": 0}
    cands = [p for p in [out / "last", *sorted(out.glob("epoch_*"))] if (p / "train_state.pt").exists()]
    if cands:
        best = max(cands, key=lambda p: json.loads((p / "state.json").read_text())["global_step"])
        ck = torch.load(best / "train_state.pt", map_location="cpu", weights_only=False)
        from safetensors.torch import load_file
        set_peft_model_state_dict(model, load_file(str(best / "adapter_model.safetensors")))
        opt.load_state_dict(ck["opt"])
        state = {k: ck[k] for k in ("epoch", "step_in_epoch", "global_step")}
        log(f"resumed from {best.name}: {state}", logf)

    def held_loss():
        if not held:
            return None
        model.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for r in held:
                tot += answer_loss(model, r["ids"], r["n_answer"], args.device).item()
                n += r["n_answer"]
        model.train()
        return tot / n

    model.train()
    t0, done_since = time.monotonic(), 0
    for epoch in range(state["epoch"], args.epochs):
        order = list(range(len(train)))
        random.Random(args.seed * 1000 + epoch).shuffle(order)
        batches = [order[i: i + args.batch] for i in range(0, len(order), args.batch)]
        if epoch == 0 and state["step_in_epoch"] == 0:
            hl = held_loss()
            log(f"held-out answer loss before training: {hl if hl is None else round(hl, 4)}", logf)
        for b in range(state["step_in_epoch"], len(batches)):
            batch = [train[i] for i in batches[b]]
            n_tok = sum(r["n_answer"] for r in batch)
            tot = 0.0
            for r in batch:
                loss = answer_loss(model, r["ids"], r["n_answer"], args.device) / n_tok
                loss.backward()
                tot += loss.item()
            for g in opt.param_groups:
                g["lr"] = lr_at(state["global_step"])
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            state = {"epoch": epoch, "step_in_epoch": b + 1, "global_step": state["global_step"] + 1}
            done_since += 1
            if state["global_step"] % args.log_every == 0 or b + 1 == len(batches):
                el = time.monotonic() - t0
                eta = el / done_since * (total - state["global_step"])
                log(f"epoch {epoch + 1}/{args.epochs} step {b + 1}/{len(batches)} (global {state['global_step']}/{total}) "
                    f"loss {tot:.4f} lr {lr_at(state['global_step'] - 1):.2e} elapsed {el / 60:.1f} min ETA {eta / 60:.0f} min", logf)
            if state["global_step"] % args.save_every == 0 and b + 1 < len(batches):
                save(model, opt, state, out / "last")
        state = {"epoch": epoch + 1, "step_in_epoch": 0, "global_step": state["global_step"]}
        save(model, opt, state, out / f"epoch_{epoch + 1}")
        if (out / "last").exists():
            shutil.rmtree(out / "last")
        hl = held_loss()
        log(f"END epoch {epoch + 1}: saved {out / f'epoch_{epoch + 1}'}; held-out answer loss "
            f"{hl if hl is None else round(hl, 4)}", logf)
    log("TRAINING DONE", logf)


if __name__ == "__main__":
    main()

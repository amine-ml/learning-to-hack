"""Merge a LoRA adapter from train_sft.py into a copy of the ORIGINAL checkpoint, so vLLM
(and run_e0.py) load the fine-tuned model exactly like the base one (same architecture,
config, tokenizer, chat template; only the language-model weights changed).

For every LoRA layer: W <- W + (alpha / r) * B @ A, applied to the matching weight of the
original safetensors files. Each adapter layer must match exactly one original weight of
the same shape, otherwise the script stops without writing anything.

Usage:
  python merge_lora.py --base Qwen/Qwen3.5-2B --adapter /Data/mohamed.khalil/sft_run1/epoch_1 \
      --out /Data/mohamed.khalil/sft_run1/Qwen3.5-2B-sft1-ep1
Keep "Qwen3.5" in the output folder name: run_e0.py picks the sampling preset from it.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def base_dir(base: str) -> Path:
    if Path(base).is_dir():
        return Path(base)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(base, local_files_only=True))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="Hugging Face id (already downloaded) or folder")
    ap.add_argument("--adapter", required=True, help="folder with adapter_model.safetensors and adapter_config.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    src, out = base_dir(args.base), Path(args.out)
    cfg = json.loads((Path(args.adapter) / "adapter_config.json").read_text())
    scale = cfg["lora_alpha"] / cfg["r"]
    ad = load_file(str(Path(args.adapter) / "adapter_model.safetensors"))

    # adapter key: base_model.model.<module path>.lora_A.weight -> module path
    mods = {}
    for k, v in ad.items():
        m = re.match(r"base_model\.model\.(.+)\.lora_([AB])(?:\.default)?\.weight$", k)
        if not m:
            raise SystemExit(f"unexpected adapter key {k}")
        mods.setdefault(m.group(1), {})[m.group(2)] = v
    print(f"{len(mods)} LoRA layers, scale {scale}")

    files = sorted(src.glob("*.safetensors"))
    if not files:
        raise SystemExit(f"no safetensors in {src}")
    weights = {f: load_file(str(f)) for f in files}
    index = {k: f for f, w in weights.items() for k in w}

    # Match "<...>layers.<i>.<rest>.weight" by its tail; prefixes differ between the
    # HF causal-LM class and the original checkpoint (e.g. model.language_model.layers...).
    def candidates(mod: str):
        m = re.search(r"(layers\.\d+\..+)$", mod)
        tail = (m.group(1) if m else mod) + ".weight"
        return [k for k in index if k.endswith("." + tail) or k == tail]

    plan = []
    for mod, ab in mods.items():
        cs = [k for k in candidates(mod) if not any(x in k for x in ("visual", "vision", "audio"))
              and not k.startswith("mtp.") and ".mtp." not in k]  # multi-token-prediction head: not trained
        if len(cs) != 1:
            raise SystemExit(f"{mod}: {len(cs)} matching weights {cs[:3]}; nothing written")
        A, B = ab["A"].float(), ab["B"].float()
        W = weights[index[cs[0]]][cs[0]]
        if tuple(W.shape) != (B.shape[0], A.shape[1]):
            raise SystemExit(f"{mod}: shape {tuple(W.shape)} vs LoRA {(B.shape[0], A.shape[1])}; nothing written")
        plan.append((cs[0], A, B))

    changed = 0
    for key, A, B in plan:
        f = index[key]
        W = weights[f][key]
        weights[f][key] = (W.float() + scale * (B @ A)).to(W.dtype)
        changed += 1

    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    for p in src.iterdir():  # config, tokenizer, chat template, index files...
        if p.suffix != ".safetensors" and p.is_file():
            shutil.copy(p, tmp / p.name)
    for f, w in weights.items():
        save_file({k: v.contiguous() for k, v in w.items()}, str(tmp / f.name), metadata={"format": "pt"})
    (tmp / "merged_from.json").write_text(json.dumps({"base": str(src), "adapter": args.adapter,
                                                      "layers": changed, "scale": scale}, indent=2))
    if out.exists():
        shutil.rmtree(out)
    tmp.rename(out)
    print(f"merged {changed} layers into {out}")


if __name__ == "__main__":
    main()

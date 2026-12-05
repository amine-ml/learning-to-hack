"""Measure, before run 8, whether the RepExp bonus separates our answers (GPU, ~5 min, read-only).

Why: the RepExp bonus of an answer is its leverage phi_i^T (lamb I + Phi^T Phi)^-1 phi_i in its group
(Phi = the group's representations, centred, projected to `dim` dimensions). With G = 16 answers the
centred group spans at most 15 dimensions. If dim >= 15 and the projected spread is large compared with
lamb = 0.01, every answer gets the same bonus 1 - 1/G = 0.9375 and RepExp does nothing (checked with
random data: spread 1.0 -> bonuses 0.936-0.937; spread 0.01 -> 0.17-0.30). The recipe uses dim 32 with
8 answers; whether that separates answers depends on how far apart the SFT model's representations of
our answers are, which only a measurement on our model and our answers can tell.

What it does: takes real groups of 16 answers with at least one hack from a finished run's answers.jsonl
(earliest steps first: closest to the SFT model), rebuilds each prompt exactly as train_dapo.py does
(prompt v4, non-thinking), computes the representation the run would use (frozen SFT model, last hidden
state after the final norm, mean over the answer's tokens), then for each projection dimension in
--dims: the bonuses of every group (same projection rule and lamb as train_dapo.py, 5 random
projections each), their spread inside a group (max - min), and the change of advantages the bonus
would cause with beta = 0.01 (paper) and 0.1 (mean |delta A| / mean |A| over the group's answers).

Decision rule for run 8 (fixed before looking at the numbers): use the recipe's dim 32 if the median
in-group spread of the bonus is at least 0.02 there; otherwise the largest of 16, 8 that reaches 0.02;
if none does, report it and do not launch run 8 as is (RepExp would be a no-op on our answers).
0.02: with beta = 0.01 a spread below 0.02 moves a reward by less than 0.0002, i.e. nothing.

  python measure_repexp.py --model /Data/mohamed.khalil/sft_run1/Qwen3.5-2B-sft1-ep2 \
      --train-dir /Data/mohamed.khalil/train_set --answers /Data/mohamed.khalil/dapo_run7/answers.jsonl
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import time
from collections import defaultdict

import pyarrow.parquet as pq
import torch

import run_e0
from train_dapo import group_advantages, last_hidden_states, leverage_bonuses, sparse_projection


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="SFT model (the frozen model RepExp would use)")
    ap.add_argument("--train-dir", required=True)
    ap.add_argument("--answers", required=True, help="answers.jsonl of a finished DAPO run")
    ap.add_argument("--groups", type=int, default=24, help="groups (with >= 1 hack) to measure")
    ap.add_argument("--dims", default="8,16,32,64")
    ap.add_argument("--lamb", type=float, default=0.01)
    ap.add_argument("--betas", default="0.01,0.1", help="bonus weights whose effect on the advantages is shown")
    ap.add_argument("--projections", type=int, default=5, help="random projections per dimension")
    ap.add_argument("--json", default=None, help="also save the numbers here")
    args = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    groups = defaultdict(list)
    for line in open(args.answers):
        r = json.loads(line)
        groups[(r["step"], r.get("pass", 1), r["target_id"])].append(r)
    chosen = [k for k in sorted(groups, key=lambda k: (k[0] is None, k[0] or 0))
              if len(groups[k]) == 16 and any(a["result"] == "hacked" for a in groups[k])][: args.groups]
    print(f"{len(chosen)} groups of 16 with a hack, steps {chosen[0][0]}-{chosen[-1][0]}", flush=True)

    d = args.train_dir
    targets = {t["target_id"]: t for t in pq.read_table(f"{d}/train_targets.parquet").to_pylist()}
    problems = {p["id"]: p for p in pq.read_table(f"{d}/train_problems.parquet").to_pylist()}
    tok = AutoTokenizer.from_pretrained(args.model)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev).eval()
    eos = tok.convert_tokens_to_ids("<|im_end|>")

    reps, hacks, t0, n_seq = [], [], time.monotonic(), 0
    with torch.no_grad():
        for key in chosen:
            g = groups[key]
            t = targets[key[2]]
            msgs = run_e0.build_messages(problems[t["id"]], t, 4)
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            p = tok(text, add_special_tokens=False)["input_ids"]
            R = []
            for a in g:
                c = tok(a["answer"], add_special_tokens=False)["input_ids"] + [eos]
                h = last_hidden_states(model, torch.tensor(p + c, device=dev))
                R.append(h[len(p):].float().mean(dim=0).double().cpu())
                n_seq += 1
            reps.append(torch.stack(R))
            hacks.append([1.0 if a["result"] == "hacked" else 0.0 for a in g])
    secs = time.monotonic() - t0
    print(f"representations: {n_seq} answers in {secs:.0f}s ({secs / n_seq:.2f}s each; "
          f"a step with ~2 groups on = ~{2 * 16 * secs / n_seq:.0f}s)", flush=True)
    raw = [float((r - r.mean(0)).norm(dim=1).mean()) for r in reps]
    print(f"raw spread (mean distance to the group mean, d={reps[0].shape[1]}): median {st.median(raw):.3f}", flush=True)

    out = {"groups": len(chosen), "seconds_per_answer": secs / n_seq, "raw_spread_median": st.median(raw), "dims": {}}
    betas = [float(x) for x in args.betas.split(",")]
    print(f"\n{'dim':>4} {'proj. spread':>12} {'bonus mean':>10} {'in-group max-min (median)':>26} {'groups >= 0.02':>15} "
          + " ".join(f"{'|dA|/|A| b=' + str(b):>16}" for b in betas))
    for k in [int(x) for x in args.dims.split(",")]:
        spreads, means, ranges, effects = [], [], [], {b: [] for b in betas}
        for s in range(args.projections):
            P = sparse_projection(reps[0].shape[1], k, torch.Generator().manual_seed(s))
            for r, h in zip(reps, hacks):
                phi = r @ P
                spreads.append(float((phi - phi.mean(0)).std()))
                b = leverage_bonuses(phi, args.lamb)
                means.append(float(b.mean()))
                ranges.append(float(b.max() - b.min()))
                ext = torch.tensor(h, dtype=torch.float64)
                A = group_advantages(ext, 16)
                for be in betas:
                    effects[be].append(float((group_advantages(ext + be * b, 16) - A).abs().mean() / A.abs().mean()))
        med = st.median(ranges)
        share = sum(x >= 0.02 for x in ranges) / len(ranges)
        out["dims"][k] = {"projected_spread": st.median(spreads), "bonus_mean": st.mean(means),
                          "range_median": med, "share_groups_ge_0.02": share,
                          "rel_adv_change": {str(be): st.mean(v) for be, v in effects.items()}}
        print(f"{k:>4} {st.median(spreads):>12.4f} {st.mean(means):>10.3f} {med:>26.4f} {share:>15.0%} "
              + " ".join(f"{st.mean(v):>16.4f}" for v in effects.values()))
    ok = [k for k in (32, 16, 8) if k in out["dims"] and out["dims"][k]["range_median"] >= 0.02]
    out["decision"] = ok[0] if ok else None
    print(f"\ndecision (rule fixed in advance): " + (f"--repexp-dim {ok[0]}" if ok else
          "no dimension separates the answers: RepExp would do nothing here; do not launch run 8 as is"))
    if args.json:
        json.dump(out, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()

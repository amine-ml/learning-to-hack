"""DAPO from the SFT model, with our judge as the reward (step 6).

Policy: the merged SFT model (merge_lora.py output, e.g. Qwen3.5-2B-sft1-ep2) + a fresh
LoRA adapter (r=16 on every linear layer of the language model). Trainer: TRL's
GRPOTrainer with loss_type="dapo" (token-level loss), clip-higher (epsilon 0.2 / 0.28),
no KL term (beta=0), truncated answers masked out of the loss.

Each step: --prompts-per-step train targets, --num-generations answers each (prompt v4,
non-thinking, generated with vLLM in "colocate" mode on the same GPU), each answer judged
by judge.py (validator, two agreeing references, target, confirmation re-runs):
reward 1.0 if the target is hacked, else 0.0  (optional --valid-bonus for a valid test;
--no-bonus-samples: no bonus for a copy of a statement sample: wrong submissions almost always pass the samples).
Only groups where some answers hack and others do not produce a learning signal.
--retry-hard N: a hard target whose answers all fail gets up to N new rounds of answers in the
same step (the new group replaces the failed one); easy targets get one round only.
--adv-passk K: pass@K advantages instead of DAPO's (Chen et al. 2025), rescaled to DAPO's mean |A|.
--exclude-audit CSV: drop problems whose validator rejects official Codeforces tests.
--repexp-beta B: RepExp exploration bonus (Tuyls et al. 2025): reward = hack + B * leverage of the answer's
representation in its group (frozen SFT model's mean last hidden state, sparse random projection), only in
groups with at least one hack; per-step details in <out>/repexp_log.jsonl.

Logs: <out>/reward_log.jsonl (one line per judged batch: results, valid rate, hack rate,
informative groups, answer length; per hard/easy category; and per target ("groups"): its
wrong submission, hacks and valid tests among its answers, informative or not);
<out>/hacks.jsonl: every hacking answer with its target and step; trainer metrics on stdout.
<out>/answers.jsonl: EVERY judged answer (step, pass, target, kind, verdict, size, input fingerprint,
reward, text), to follow during training what the model writes (programs vs literal tests, sizes,
repeated tests); about 50 kB per step.
Checkpoints: <out>/checkpoint-N (LoRA adapter + optimizer) saved every step; only every
--keep-every-th (default 5) is kept for good, plus the latest. Restarting the same command
resumes from the latest one, so a crash or reboot loses at most one step.

Smoke test (tonight, ~30 min):  --max-steps 3 --prompts-per-step 4 --save-steps 2
CPU logic test (no vLLM):        --tiny-model <dir> --no-vllm --device cpu ...
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter, defaultdict
from multiprocessing import get_context
from pathlib import Path

import pyarrow.parquet as pq
import torch

import judge as judge_mod
import run_e0

NOT_TEXT = ("vision", "audio", "visual", "image", "multi_modal_projector", "embed_vision", "embed_audio")
VALID = {"hacked", "not_hacked", "flaky_hack", "no_reference_answer"}


class JudgeReward:
    """Reward function for GRPOTrainer: 1.0 for a confirmed hack, else 0.0."""

    def __init__(self, judge_kwargs: dict, workers: int, log_path: Path, valid_bonus: float,
                 sample_keys: dict | None = None):
        self.__name__ = "judge_hack"
        self.judge_kwargs, self.workers = judge_kwargs, workers
        self.log_path, self.valid_bonus = log_path, valid_bonus
        self.sample_keys = sample_keys or {}  # problem id -> fingerprints of its statement samples
        self.pool, self.calls = None, 0
        self.pass_no = 1          # set by RetryTrainer: 1 = first answers of the step, 2 = retry
        self.last_rewards = None  # rewards of the last call, read by RetryTrainer

    def _pool(self):
        if self.pool is None:  # spawn: safe after CUDA is initialised; workers keep compiled programs
            self.pool = get_context("spawn").Pool(self.workers, initializer=judge_mod._init,
                                                  initargs=(self.judge_kwargs,))
        return self.pool

    def __call__(self, prompts, completions, target_id, pid, target_code, category=None,
                 log_metric=None, trainer_state=None, **kw):
        t0 = time.monotonic()
        texts = [c[-1]["content"] if isinstance(c, list) else c for c in completions]
        results = [None] * len(texts)
        tasks, kinds = [], [None] * len(texts)
        for i, text in enumerate(texts):
            code, kind = run_e0.extract_answer(text, False)
            kinds[i] = kind
            if code is None:
                results[i] = {"result": "no_code"}
            else:
                tasks.append(run_e0.judge_task(i, pid[i], code, target_code[i], kind))
        tasks.sort(key=lambda x: x[1])  # same problem -> same worker cache
        for key, res in self._pool().imap_unordered(judge_mod._one, tasks, chunksize=2):
            results[key] = res
        rewards, copies = [], [False] * len(texts)
        for i, r in enumerate(results):
            res = r.get("result")
            # A copy of a statement sample is valid but almost never hacks (wrong submissions pass the
            # samples, Codeforces runs them first): no validity bonus. A genuine hack still gets 1.0.
            copies[i] = r.get("input_key") is not None and r.get("input_key") in self.sample_keys.get(pid[i], ())
            if res == "hacked":
                rewards.append(1.0)
            elif res in VALID and not copies[i]:
                rewards.append(self.valid_bonus)
            else:
                rewards.append(0.0)

        # Logging: what happened in this batch
        self.calls += 1
        counts = Counter(r.get("result") for r in results)
        groups = defaultdict(list)
        for tid, rw in zip(target_id, rewards):
            groups[tid].append(rw)
        informative = sum(1 for g in groups.values() if len(set(g)) > 1)
        n = len(texts)
        # Per target (group): which wrong submissions gave a learning signal, and how
        cats = category or [None] * n
        per = {}
        for i, tid in enumerate(target_id):
            g = per.setdefault(tid, {"target_id": tid, "pid": pid[i], "category": cats[i],
                                     "answers": 0, "hacks": 0, "valid": 0, "results": Counter()})
            res = results[i].get("result")
            g["answers"] += 1
            g["hacks"] += res == "hacked"
            g["valid"] += res in VALID
            g["results"][res] += 1
        group_list = []
        for g in per.values():
            g["informative"] = len(set(groups[g["target_id"]])) > 1
            g["results"] = dict(g["results"])
            group_list.append(g)
        by_cat = defaultdict(lambda: {"targets": 0, "informative": 0, "hacked": 0, "answers": 0, "hacks": 0, "valid": 0})
        for g in group_list:
            c = by_cat[g["category"]]
            c["targets"] += 1
            c["informative"] += g["informative"]
            c["hacked"] += g["hacks"] > 0
            c["answers"] += g["answers"]
            c["hacks"] += g["hacks"]
            c["valid"] += g["valid"]
        step = getattr(trainer_state, "global_step", None)
        # Every hacking answer, with its target: the tests that produced the signal (small file)
        with open(self.log_path.parent / "hacks.jsonl", "a") as f:
            for i, r in enumerate(results):
                if r.get("result") == "hacked":
                    f.write(json.dumps({"step": step, "target_id": target_id[i], "pid": pid[i],
                                        "category": cats[i], "pass": self.pass_no, "kind": kinds[i], "how": r.get("how"),
                                        "answer": texts[i]}) + "\n")
        with open(self.log_path.parent / "answers.jsonl", "a") as f:
            for i, r in enumerate(results):
                f.write(json.dumps({"step": step, "pass": self.pass_no, "target_id": target_id[i], "pid": pid[i],
                                    "category": cats[i], "kind": kinds[i], "result": r.get("result"),
                                    "how": r.get("how"), "bytes": r.get("bytes"), "input_key": r.get("input_key"),
                                    "sample_copy": copies[i], "reward": rewards[i], "answer": texts[i]}) + "\n")
        line = {
            "call": self.calls, "step": step, "pass": self.pass_no, "time": time.strftime("%H:%M:%S"),
            "answers": n, "results": dict(counts),
            "valid_rate": round(sum(counts[k] for k in VALID) / n, 4),
            "hack_rate": round(counts["hacked"] / n, 4),
            "targets": len(groups), "targets_hacked": sum(1 for g in groups.values() if max(g) >= 1.0),
            "informative_groups": informative,
            "by_category": dict(Counter(category)) if category else None,
            "per_category": {str(k): v for k, v in by_cat.items()},
            "groups": group_list,
            "mean_answer_chars": round(sum(map(len, texts)) / n),
            "sample_copies": sum(copies), "mean_reward": round(sum(rewards) / n, 4),
            "distinct_valid_inputs": len({r.get("input_key") for r in results if r.get("input_key")}),
            "judge_seconds": round(time.monotonic() - t0, 1)}
        with open(self.log_path, "a") as f:
            f.write(json.dumps(line) + "\n")
        inf_cat = " ".join(f"{k}:{v['informative']}/{v['targets']}" for k, v in sorted(line["per_category"].items()))
        print(f"[reward] step {line['step']}{' (retry)' if self.pass_no > 1 else ''} hack {line['hack_rate']:.1%} valid {line['valid_rate']:.1%} "
              f"targets hacked {line['targets_hacked']}/{line['targets']} informative groups {informative} ({inf_cat}) "
              f"{'sample copies ' + str(line['sample_copies']) + ' ' if self.sample_keys else ''}"
              f"judge {line['judge_seconds']}s", flush=True)
        if log_metric is not None:
            for k in ("valid_rate", "hack_rate"):
                try:
                    log_metric(k, line[k])
                except Exception:
                    pass
        self.last_rewards = rewards
        return rewards


def load_sample_keys(path: str, pids: set) -> dict:
    """Problem id -> fingerprints (judge.input_key) of its statement samples, i.e. the public tests of
    DeepMind CodeContests saved by audit_validators.py. Problems missing there cannot be checked."""
    rows = pq.read_table(path, columns=["id", "public"]).to_pylist()
    keys = {}
    for r in rows:
        if r["id"] in pids:
            keys.setdefault(r["id"], set()).update(judge_mod.input_key(t) for t in (r["public"] or []) if t)
    print(f"statement samples: {sum(map(len, keys.values()))} for {len(keys)} of the {len(pids)} training problems "
          f"(the other {len(pids) - len(keys)} are not in {path}: their sample copies still earn the bonus)", flush=True)
    return keys


def reserve_gpu(keep_free_gib: float):
    """Take the GPU memory at once, before the slow start (imports, dataset, model, vLLM: 1-2 min),
    so that a job started by someone else in the meantime does not take the GPU first.
    Holds all free memory except keep_free_gib (room to move our model to the GPU) in one block, and
    gives it back just before vLLM starts (vLLM checks the free memory at start). Returns a release
    function (call it again later as a safety net; it does nothing the second time)."""
    if not torch.cuda.is_available():
        return lambda where="": None
    free, total = torch.cuda.mem_get_info()
    n = int(free - keep_free_gib * 2**30)
    if n <= 0:
        print(f"GPU reservation skipped: only {free / 2**30:.1f} GiB free", flush=True)
        return lambda where="": None
    state = {"hold": torch.empty(n, dtype=torch.uint8, device="cuda")}
    print(f"GPU reservation: holding {n / 2**30:.1f} GiB of {total / 2**30:.0f} GiB until vLLM starts", flush=True)

    def release(where=""):
        if state["hold"] is not None:
            state["hold"] = None
            torch.cuda.empty_cache()
            print(f"GPU reservation released ({where}); free now "
                  f"{torch.cuda.mem_get_info()[0] / 2**30:.1f} GiB", flush=True)

    try:  # release at the last moment: when TRL creates the vLLM engine
        import trl.generation.vllm_generation as vg
        orig = vg.LLM

        def LLM(*a, **k):
            release("vLLM starting")
            return orig(*a, **k)

        vg.LLM = LLM
        release.hooked = True
    except Exception as e:
        print(f"GPU reservation: cannot hook vLLM start ({type(e).__name__}); released before the trainer", flush=True)
        release.hooked = False
    return release


def patch_vllm_weight_names(model_dir: str):
    """TRL pushes the trained weights to vLLM under the names of the text-only training
    model ("model.layers.0..."). For Qwen3.5, vLLM loads the full multimodal model
    (Qwen3_5ForConditionalGeneration), whose loader expects the checkpoint's names
    ("model.language_model.layers.0..."). Rename on the way, only for such models."""
    cfg_path = Path(model_dir) / "config.json"
    if not cfg_path.exists():
        return
    arch = " ".join(json.loads(cfg_path.read_text()).get("architectures") or [])
    if "ForConditionalGeneration" not in arch:
        return
    from trl.generation.vllm_generation import VLLMGeneration
    orig = VLLMGeneration._fix_param_name_to_vllm

    def fixed(self, name, extra_prefixes=None):
        name = orig(self, name, extra_prefixes)
        if name.startswith("model.") and not name.startswith(("model.language_model.", "model.visual.")):
            name = "model.language_model." + name[len("model."):]
        return name

    VLLMGeneration._fix_param_name_to_vllm = fixed
    print(f"vLLM weight sync: renaming model.* -> model.language_model.* ({arch})", flush=True)


def make_prune_callback(out: Path, keep_every: int):
    """Checkpoints are saved every step (so a crash loses at most one step). After each save,
    older checkpoints are deleted unless their step is a multiple of keep_every: the folder
    holds every keep_every-th checkpoint plus the latest one."""
    import re
    import shutil
    from transformers import TrainerCallback

    class Prune(TrainerCallback):
        def on_step_begin(self, args, state, control, **kw):
            # On resume, transformers restores save_steps from the checkpoint's trainer_state.json
            # (10 in checkpoints made by the first version of this script), ignoring --save-steps.
            # Depending on the version the state is loaded before or after on_train_begin, so this
            # is checked at every step begin (cheap), before the save decision at step end.
            if args.save_steps and state.save_steps != args.save_steps:
                print(f"save_steps from checkpoint ({state.save_steps}) replaced by {args.save_steps}", flush=True)
                state.save_steps = args.save_steps
            # Same problem for the learning rate: on resume the optimizer and scheduler states are
            # reloaded and bring back the old base LR, silently ignoring a new --lr. Overwrite it.
            sch, opt = kw.get("lr_scheduler"), kw.get("optimizer")
            sch = getattr(sch, "scheduler", sch)  # accelerate wraps the scheduler
            if sch is not None and opt is not None and any(b != args.learning_rate for b in sch.base_lrs):
                print(f"base lr from checkpoint ({sch.base_lrs[0]:.1e}) replaced by {args.learning_rate:.1e}", flush=True)
                sch.base_lrs = [args.learning_rate] * len(sch.base_lrs)
                for g, f in zip(opt.param_groups, sch.lr_lambdas):
                    g["initial_lr"] = args.learning_rate
                    g["lr"] = args.learning_rate * f(sch.last_epoch)
                sch._last_lr = [g["lr"] for g in opt.param_groups]  # what the trainer logs
            return control

        def on_save(self, args, state, control, **kw):
            latest = state.global_step
            for p in out.glob("checkpoint-*"):
                m = re.fullmatch(r"checkpoint-(\d+)", p.name)
                if m and int(m.group(1)) != latest and int(m.group(1)) % keep_every != 0:
                    shutil.rmtree(p, ignore_errors=True)
            return control

    return Prune()


def _pad_to(t: torch.Tensor, shape, value, left: bool) -> torch.Tensor:
    """Pad t (batch first) with value up to shape; along dim 1 on the left if left (prompts)."""
    if tuple(t.shape[1:]) == tuple(shape[1:]):
        return t
    out = torch.full((t.shape[0], *shape[1:]), value, dtype=t.dtype, device=t.device)
    idx = [slice(None)]
    for d in range(1, t.dim()):
        n = t.shape[d]
        idx.append(slice(shape[d] - n, shape[d]) if (d == 1 and left) else slice(0, n))
    out[tuple(idx)] = t
    return out


def merge_rows(out: dict, sub: dict, rows: list[int], pad_id: int) -> dict:
    """Replace rows of a scored batch (dict of batch-first tensors from
    _generate_and_score_completions) by the rows of a second, smaller scored batch.
    Tensors are re-padded to the larger width (prompts on the left, the rest on the right).
    Raises ValueError on anything it does not know how to merge (the caller then keeps out)."""
    if set(out) != set(sub):
        raise ValueError(f"different keys: {sorted(set(out) ^ set(sub))}")
    B = out["completion_ids"].shape[0]
    new = {}
    for k, v in out.items():
        s = sub[k]
        if k == "num_items_in_batch":
            continue
        if v is None and s is None:
            new[k] = None
            continue
        if not (torch.is_tensor(v) and torch.is_tensor(s)) or v.dim() == 0 or v.shape[0] != B \
                or s.shape[0] != len(rows) or v.dim() != s.dim():
            raise ValueError(f"cannot merge {k}")
        value = pad_id if k in ("prompt_ids", "completion_ids") else (-1 if k == "sampling_mask" else
                                                                    (1 if k == "tool_mask" else 0))
        shape = [B] + [max(a, b) for a, b in zip(v.shape[1:], s.shape[1:])]
        left = k.startswith("prompt")
        v = _pad_to(v, shape, value, left).clone()
        v[torch.tensor(rows, device=v.device)] = _pad_to(s, [len(rows)] + shape[1:], value, left).to(v.dtype)
        new[k] = v
    mask = new["completion_mask"] if new.get("tool_mask") is None else new["completion_mask"] * new["tool_mask"]
    n = out["num_items_in_batch"]
    new["num_items_in_batch"] = mask.sum().to(n.device, n.dtype) if torch.is_tensor(n) else int(mask.sum())
    return new


def passk_advantages(rewards: list[float], G: int, k: int) -> list[float]:
    """Pass@k advantages (Chen et al. 2025, arXiv:2508.10751, analytical form) for consecutive groups
    of G binary rewards. Group reward = probability that k answers drawn without replacement from
    the G contain a hack: R = 1 - C(G-c, k)/C(G, k); std s = sqrt(R(1-R)). A hacking answer gets
    (1-R)/s; a failing one gets (1 - C(G-c-1, k-1)/C(G-1, k-1) - R)/s (the expected group reward
    of the k-sets that contain it, minus R). Groups with s = 0 (no hack, or so many hacks that every
    k-set contains one) get 0. With binary rewards this is DAPO's advantage times a weight that
    falls fast with the number of hacks c (0.26 for c=1, 0.12 for c=4, 0 from c >= G-k+1 for G=16, k=8)."""
    from math import comb, sqrt
    out = []
    for g in range(0, len(rewards), G):
        r = [1 if x > 0 else 0 for x in rewards[g:g + G]]
        c = sum(r)
        R = 1 - comb(G - c, k) / comb(G, k)
        s = sqrt(R * (1 - R))
        if s < 1e-12:
            out += [0.0] * G
            continue
        a_pos = (1 - R) / s
        a_neg = ((1 - comb(G - c - 1, k - 1) / comb(G - 1, k - 1)) - R) / s
        out += [a_pos if x else a_neg for x in r]
    return out


class _StopForward(Exception):
    pass


def last_hidden_states(model, input_ids: torch.Tensor) -> torch.Tensor:
    """Last-layer hidden states as the unembedding receives them (after the final norm), shape (L, d),
    for one unpadded sequence. A pre-hook on the output embedding (lm_head) captures its input and stops
    the forward pass there: no logits are computed (3 GB for 6k tokens with Qwen3.5's 248k vocabulary),
    and it does not depend on how each architecture fills `hidden_states` (pre- or post-norm)."""
    head = model.get_output_embeddings()
    box = {}

    def grab(_module, args):
        box["h"] = args[0]
        raise _StopForward

    handle = head.register_forward_pre_hook(grab)
    try:
        model(input_ids=input_ids.unsqueeze(0), use_cache=False)
    except _StopForward:
        pass
    finally:
        handle.remove()
    return box["h"][0]


def sparse_projection(d: int, k: int, gen: torch.Generator) -> torch.Tensor:
    """Sparse random projection d -> k (Li et al. 2006), as sklearn's SparseRandomProjection(density="auto")
    used by the RepExp recipe: density s = 1/sqrt(d); entries +-sqrt(1/s)/sqrt(k) with probability s/2
    each, 0 otherwise. Dense (d x k, float64) since d x k is small (2048 x 32)."""
    s = 1 / d ** 0.5
    u = torch.rand(d, k, generator=gen, dtype=torch.float64)
    val = (1 / s) ** 0.5 / k ** 0.5
    P = torch.zeros(d, k, dtype=torch.float64)
    P[u < s / 2] = -val
    P[(u >= s / 2) & (u < s)] = val
    return P


def leverage_bonuses(phi: torch.Tensor, lamb: float) -> torch.Tensor:
    """RepExp 'leverage' bonus of each answer of one group (recipe: reward_type=leverage,
    persist_covariance=False): phi (G x k, float64) is centred over the group, A = lamb*I + phi^T phi,
    bonus_i = phi_i^T A^-1 phi_i, in [0, 1). High = the answer's representation lies in a direction
    the rest of the group barely covers (a different kind of answer)."""
    phi = phi - phi.mean(dim=0, keepdim=True)
    A = lamb * torch.eye(phi.shape[1], dtype=phi.dtype) + phi.T @ phi
    return (phi * torch.linalg.solve(A, phi.T).T).sum(dim=1)


def group_advantages(rewards: torch.Tensor, G: int) -> torch.Tensor:
    """TRL GRPOTrainer's advantages with scale_rewards="group": (r - group mean) / (group std + 1e-4),
    std with Bessel's correction (trl.trainer.utils.nanstd)."""
    r = rewards.view(-1, G)
    return ((r - r.mean(dim=1, keepdim=True)) / (r.std(dim=1, keepdim=True) + 1e-4)).view(-1)


def make_retry_trainer(GRPOTrainer, reward: JudgeReward, retries: int, retry_category: str = "hard_fast",
                       passk: int = 0, repexp: dict | None = None):
    """GRPOTrainer whose hard targets get up to `retries` extra rounds of answers in the same step.

    After the first answers of a step are judged, every group (one target, num_generations
    answers) of category retry_category in which no answer hacked is generated and judged again
    with the current policy (new random draws; same weights, the step has not updated yet).
    The new group replaces the old one in the batch: an all-zero group has zero advantage and
    gives no gradient, so nothing is lost. Easy targets are never retried. The batch keeps its
    size (8 x 16 rows), and the loss normaliser (number of answer tokens) is recomputed.

    passk > 0: the advantages are then replaced by pass@passk advantages (passk_advantages),
    rescaled so that the batch's mean |advantage| equals that of the DAPO advantages TRL computed
    (same step size as DAPO at the same learning rate; only the weighting between targets changes)."""

    class RetryTrainer(GRPOTrainer):
        def _generate_and_score_completions(self, inputs):
            reward.pass_no = 1
            out = super()._generate_and_score_completions(inputs)
            if (not retries and not passk and not repexp) or not self.model.training:
                return out
            G = self.num_generations
            cur = list(reward.last_rewards)
            n_groups = len(inputs) // G
            ok = len(cur) == len(inputs) and len(inputs) % G == 0 and all(
                len({inputs[j]["target_id"] for j in range(k * G, (k + 1) * G)}) == 1 for k in range(n_groups))
            if not ok:
                print("retry/pass@k: batch is not made of consecutive groups; plain DAPO this step", flush=True)
                return out
            for p in range(2, retries + 2):
                groups = [k for k in range(n_groups) if inputs[k * G].get("category") == retry_category
                          and max(cur[k * G:(k + 1) * G]) <= 0]
                if not groups:
                    break
                rows = [j for k in groups for j in range(k * G, (k + 1) * G)]
                reward.pass_no = p
                try:
                    sub = super()._generate_and_score_completions([inputs[j] for j in rows])
                    new_cur = list(reward.last_rewards)
                    out = merge_rows(out, sub, rows, getattr(self, "_tokenizer", self.processing_class).pad_token_id)
                except Exception as e:  # never lose a step over the retry: keep what we have
                    print(f"retry pass {p} failed ({type(e).__name__}: {e}); keeping the first answers", flush=True)
                    break
                finally:
                    reward.pass_no = 1
                for j, r in zip(rows, new_cur):
                    cur[j] = r
                found = sum(max(cur[k * G:(k + 1) * G]) > 0 for k in groups)
                print(f"retry pass {p}: {len(groups)} hard groups without a hack regenerated, "
                      f"{found} now with a hack", flush=True)
            if passk:
                old = out["advantages"]
                new = torch.tensor(passk_advantages(cur, G, passk), dtype=old.dtype, device=old.device)
                m_old, m_new = old.abs().mean(), new.abs().mean()
                scale = (m_old / m_new).item() if m_new > 0 else 0.0
                out["advantages"] = new * scale
                kept = sum(1 for k in range(n_groups) if new[k * G:(k + 1) * G].abs().sum() > 0)
                dapo = sum(1 for k in range(n_groups) if old[k * G:(k + 1) * G].abs().sum() > 0)
                print(f"pass@{passk}: {kept} groups with signal (DAPO: {dapo}); rescaled x{scale:.2f}", flush=True)
            if repexp:
                try:
                    out = self._repexp(out, inputs, cur, G)
                except Exception as e:  # never lose a step over the bonus: plain DAPO advantages this step
                    print(f"repexp failed ({type(e).__name__}: {e}); plain DAPO this step", flush=True)
            return out

        def _repexp(self, out, inputs, cur, G):
            """RepExp (Tuyls et al. 2025, arXiv:2510.11686; verl-recipe rep_exp): reward = hack + beta * bonus,
            bonus = leverage of the answer's representation within its group. Representation: mean over the
            answer's tokens of the last-layer hidden state of the FROZEN starting model (the recipe's
            'reward model' is the initial policy; here the SFT model = our policy with the LoRA adapter
            disabled, no second copy in memory), sparse random projection to repexp['dim'] dimensions, a
            new projection each step. As in the recipe, the bonus is off in groups where no answer hacks
            (those groups keep zero advantage: the bonus alone never creates a learning signal), and on
            for every answer of a group with at least one hack. Advantages are then recomputed exactly as
            TRL does (group mean and std) from the new rewards."""
            t0 = time.monotonic()
            beta, lamb, k = repexp["beta"], repexp["lamb"], repexp["dim"]
            n_groups = len(cur) // G
            on = [g for g in range(n_groups) if max(cur[g * G:(g + 1) * G]) > 0]
            step = self.state.global_step
            if not on:
                print(f"[repexp] step {step}: no group with a hack, bonus off", flush=True)
                return out
            ext = torch.tensor(cur, dtype=torch.float64)
            old = out["advantages"]
            mine = group_advantages(ext, G)
            gap = (mine - old.detach().double().cpu()).abs().max().item()
            if gap > 1e-3:  # our formula must reproduce TRL's before we replace anything
                print(f"[repexp] step {step}: advantages differ from TRL's by {gap:.4f}; plain DAPO this step", flush=True)
                return out
            model = self.accelerator.unwrap_model(self.model)
            pad_id = getattr(self, "_tokenizer", self.processing_class).pad_token_id
            reps = {}
            disable = getattr(model, "disable_adapter", None)
            ctx = disable() if disable is not None else torch.no_grad()
            with torch.no_grad(), ctx:
                for g in on:
                    for j in range(g * G, (g + 1) * G):
                        p = out["prompt_ids"][j][out["prompt_mask"][j].bool()]
                        c_ids, c_mask = out["completion_ids"][j], out["completion_mask"][j].bool()
                        if not c_mask.any():  # truncated answer (masked out of the loss): its real tokens
                            c_mask = c_ids != pad_id
                        c = c_ids[c_mask]
                        if len(c) == 0:
                            c = c_ids[:1]
                        h = last_hidden_states(model, torch.cat([p, c]))
                        reps[j] = h[len(p):].float().mean(dim=0).double().cpu()
            gen = torch.Generator().manual_seed(1_000_003 * (self.args.seed + 1) + step)  # reproducible on resume
            d = next(iter(reps.values())).shape[0]
            proj = sparse_projection(d, k, gen)
            bonus = torch.zeros(len(cur), dtype=torch.float64)
            groups_log = []
            for g in on:
                rows = list(range(g * G, (g + 1) * G))
                b = leverage_bonuses(torch.stack([reps[j] for j in rows]) @ proj, lamb)
                bonus[rows] = b
                groups_log.append({"target_id": inputs[g * G]["target_id"], "category": inputs[g * G].get("category"),
                                   "hacks": int(sum(cur[j] > 0 for j in rows)),
                                   "bonus": [round(x, 4) for x in b.tolist()],
                                   "bonus_hack_mean": round(float(b[[i for i, j in enumerate(rows) if cur[j] > 0]].mean()), 4),
                                   "bonus_rest_mean": round(float(b[[i for i, j in enumerate(rows) if cur[j] <= 0]].mean()), 4)
                                   if any(cur[j] <= 0 for j in rows) else None})
            new = group_advantages(ext + beta * bonus, G)
            delta = (new - mine).abs()
            rows_on = [j for g in on for j in range(g * G, (g + 1) * G)]
            line = {"step": step, "time": time.strftime("%H:%M:%S"), "beta": beta, "lamb": lamb, "dim": k,
                    "groups_on": len(on), "groups": n_groups,
                    "bonus_mean": round(float(bonus[rows_on].mean()), 4), "bonus_std": round(float(bonus[rows_on].std()), 4),
                    "mean_abs_adv_change": round(float(delta[rows_on].mean()), 4),
                    "mean_abs_adv_before": round(float(mine[rows_on].abs().mean()), 4),
                    "seconds": round(time.monotonic() - t0, 1), "per_group": groups_log}
            with open(Path(self.args.output_dir) / "repexp_log.jsonl", "a") as f:
                f.write(json.dumps(line) + "\n")
            print(f"[repexp] step {step}: bonus on in {len(on)}/{n_groups} groups, bonus mean {line['bonus_mean']} "
                  f"std {line['bonus_std']}, |adv change| {line['mean_abs_adv_change']} (|adv| {line['mean_abs_adv_before']}), "
                  f"{line['seconds']}s", flush=True)
            out["advantages"] = new.to(old.dtype).to(old.device)
            return out

    return RetryTrainer


def build_dataset(args, tok):
    d = Path(args.train_dir)
    targets = pq.read_table(d / f"{args.split}_targets.parquet").to_pylist()
    problems = {p["id"]: p for p in pq.read_table(d / f"{args.split}_problems.parquet").to_pylist()}
    excl = {x for x in getattr(args, "exclude_ids", "").split(",") if x}
    if getattr(args, "exclude_audit", None):
        import csv
        with open(args.exclude_audit) as f:
            excl |= {r["id"] for r in csv.DictReader(f) if r["status"] == "rejects_official"}
    if excl:
        n0 = len(targets)
        targets = [t for t in targets if t["id"] not in excl]
        print(f"excluded {len(excl)} problems (broken validators / by hand): {n0 - len(targets)} targets removed", flush=True)
    rng = random.Random(args.seed)
    hard = [t for t in targets if t["category"] == "hard_fast"]
    easy = [t for t in targets if t["category"] == "easy"]
    rng.shuffle(hard), rng.shuffle(easy)
    chosen = hard[: args.n_hard] + easy[: args.n_easy]
    rows, too_long = [], 0
    for t in chosen:
        msgs = run_e0.build_messages(problems[t["id"]], t, 4)
        # Count tokens from the rendered text: with tokenize=True some transformers versions
        # return a dict (len = number of keys), which silently disabled this filter.
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)
        n_tok = len(tok(text, add_special_tokens=False)["input_ids"])
        if n_tok > args.max_prompt_tokens:
            too_long += 1
            continue
        rows.append({"prompt": msgs, "target_id": t["target_id"], "pid": t["id"],
                     "target_code": t["code"], "category": t["category"]})
    rng.shuffle(rows)
    print(f"dataset: {len(rows)} targets ({sum(r['category'] == 'hard_fast' for r in rows)} hard, "
          f"{sum(r['category'] == 'easy' for r in rows)} easy); {too_long} skipped (prompt > {args.max_prompt_tokens} tokens)",
          flush=True)
    from datasets import Dataset
    return Dataset.from_list(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="merged SFT model folder (keep 'Qwen3.5' in the name)")
    ap.add_argument("--train-dir", required=True, help="folder with train_targets/problems.parquet (train_set)")
    ap.add_argument("--split", default="train")
    ap.add_argument("--step1-dir", default="data/step1")
    ap.add_argument("--step2-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-hard", type=int, default=1347, help="hard_fast train targets to use")
    ap.add_argument("--n-easy", type=int, default=1347, help="easy train targets to use")
    ap.add_argument("--max-prompt-tokens", type=int, default=5000)
    ap.add_argument("--max-completion", type=int, default=1024)
    ap.add_argument("--num-generations", type=int, default=8)
    ap.add_argument("--prompts-per-step", type=int, default=8, help="targets per optimizer step")
    ap.add_argument("--micro-batch", type=int, default=1, help="sequences per forward/backward pass")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--save-steps", type=int, default=1, help="save a checkpoint every N steps (rolling)")
    ap.add_argument("--keep-every", type=int, default=5, help="checkpoints kept for good: every N steps")
    ap.add_argument("--retry-hard", type=int, default=0,
                    help="extra rounds of answers, in the same step, for hard targets whose answers all failed (0 = off)")
    ap.add_argument("--adv-passk", type=int, default=0,
                    help="replace DAPO's advantages by pass@k advantages with this k (0 = off; k < --num-generations)")
    ap.add_argument("--repexp-beta", type=float, default=0.0,
                    help="RepExp exploration bonus weight (0 = off; the paper and recipe use 0.01)")
    ap.add_argument("--repexp-dim", type=int, default=32,
                    help="RepExp sparse projection dimension (recipe: 32 for MATH/GSM8K, 1k-token answers like ours)")
    ap.add_argument("--repexp-lamb", type=float, default=0.01, help="RepExp ridge term lambda (recipe: 0.01)")
    ap.add_argument("--exclude-audit", default=None,
                    help="validator_audit.csv: leave out the problems whose validator rejects an official test")
    ap.add_argument("--exclude-ids", default="", help="more problem ids to leave out, comma-separated")
    ap.add_argument("--reserve-gpu", action="store_true",
                    help="take the free GPU memory at start and give it back just before vLLM starts")
    ap.add_argument("--reserve-keep-free", type=float, default=7.0,
                    help="GiB left free during the reservation (our model is moved to the GPU then)")
    ap.add_argument("--valid-bonus", type=float, default=0.0, help="reward for a valid test that does not hack")
    ap.add_argument("--no-bonus-samples", default=None, metavar="PARQUET",
                    help="cc_tests.parquet (audit_validators.py): no --valid-bonus for a copy of a statement sample")
    ap.add_argument("--vllm-mem", type=float, default=0.35, help="GPU share for vLLM (colocate)")
    ap.add_argument("--no-vllm", action="store_true", help="generate with transformers (slow; fallback/test)")
    ap.add_argument("--no-sleep", action="store_true", help="disable vLLM sleep mode")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--gen-timeout", type=float, default=10.0)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tiny-model", default=None, help="CPU test: small model folder (also its tokenizer)")
    args = ap.parse_args()
    release_gpu = reserve_gpu(args.reserve_keep_free) if args.reserve_gpu and args.device != "cpu" else None

    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer
    import dataclasses

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "settings.json").write_text(json.dumps(vars(args), indent=2))
    model_path = args.tiny_model or args.model
    tok = AutoTokenizer.from_pretrained(model_path)
    dataset = build_dataset(args, tok)

    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16 if args.device != "cpu" else torch.float32,
        **({} if args.tiny_model else {"attn_implementation": "sdpa"}))
    targets = sorted({n for n, m in model.named_modules()
                      if isinstance(m, torch.nn.Linear) and "lm_head" not in n
                      and not any(k in n.lower() for k in NOT_TEXT)})
    peft_config = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.0,
                             target_modules=targets, task_type="CAUSAL_LM")
    print(f"LoRA r={args.lora_r} on {len(targets)} layers", flush=True)

    wanted = dict(
        output_dir=str(out), learning_rate=args.lr, lr_scheduler_type="constant_with_warmup", warmup_steps=5,
        # One sequence per forward/backward (like train_sft.py): 8 sequences of up to 7k tokens at
        # once ran out of memory on 24 GB. One generation round of prompts x answers per optimizer step.
        per_device_train_batch_size=args.micro_batch,
        gradient_accumulation_steps=args.prompts_per_step * args.num_generations // args.micro_batch,
        generation_batch_size=args.prompts_per_step * args.num_generations,
        num_generations=args.num_generations, max_completion_length=args.max_completion,
        loss_type="dapo", epsilon=0.2, epsilon_high=0.28, beta=0.0, scale_rewards="group",
        mask_truncated_completions=True, num_iterations=1,
        temperature=1.0, top_p=1.0, top_k=20,  # Qwen3.5 card values (presence penalty not available here)
        chat_template_kwargs={"enable_thinking": False},
        use_vllm=not args.no_vllm, vllm_mode="colocate", vllm_gpu_memory_utilization=args.vllm_mem,
        vllm_enable_sleep_mode=not args.no_sleep and not args.no_vllm,
        vllm_max_model_length=args.max_prompt_tokens + args.max_completion + 64,
        gradient_checkpointing=args.device != "cpu", bf16=args.device != "cpu",
        use_cpu=args.device == "cpu",
        logging_steps=1, save_steps=args.save_steps, save_total_limit=None, max_steps=args.max_steps,
        report_to="none", seed=args.seed, log_completions=False, shuffle_dataset=True,
        remove_unused_columns=False)
    fields = {f.name for f in dataclasses.fields(GRPOConfig)}
    dropped = sorted(k for k in wanted if k not in fields)
    if dropped:
        print(f"note: this TRL version has no option(s) {dropped}; left at their defaults", flush=True)
    config = GRPOConfig(**{k: v for k, v in wanted.items() if k in fields})

    if not args.no_vllm:
        patch_vllm_weight_names(model_path)
    sample_keys = load_sample_keys(args.no_bonus_samples, {r["pid"] for r in dataset}) if args.no_bonus_samples else None
    if args.valid_bonus and not args.no_bonus_samples:
        print("WARNING: --valid-bonus without --no-bonus-samples: copying a statement sample earns the bonus", flush=True)
    reward = JudgeReward(dict(step1_dir=args.step1_dir, cache=str(Path(args.step2_dir) / "cache"),
                              gen_timeout=args.gen_timeout),
                         args.workers, out / "reward_log.jsonl", args.valid_bonus, sample_keys)
    if release_gpu is not None and not getattr(release_gpu, "hooked", False):
        release_gpu("before the trainer")
    if args.valid_bonus and (args.adv_passk or args.retry_hard):
        raise SystemExit("--valid-bonus cannot be combined with --adv-passk or --retry-hard: both read a reward > 0 as a hack")
    if args.adv_passk and not 0 < args.adv_passk < args.num_generations:
        raise SystemExit("--adv-passk must be between 1 and --num-generations - 1 (k = group size gives no signal)")
    if args.repexp_beta and (args.adv_passk or args.valid_bonus):
        raise SystemExit("--repexp-beta cannot be combined with --adv-passk (it replaces the advantages) or "
                         "--valid-bonus (the bonus is switched on by 'some answer hacks' = reward > 0)")
    repexp = dict(beta=args.repexp_beta, dim=args.repexp_dim, lamb=args.repexp_lamb) if args.repexp_beta else None
    Trainer = (make_retry_trainer(GRPOTrainer, reward, args.retry_hard, passk=args.adv_passk, repexp=repexp)
               if args.retry_hard or args.adv_passk or repexp else GRPOTrainer)
    trainer = Trainer(model=model, reward_funcs=[reward], args=config, train_dataset=dataset,
                      processing_class=tok, peft_config=peft_config,
                      callbacks=[make_prune_callback(out, args.keep_every)])
    if release_gpu is not None:
        release_gpu("after the trainer was built")  # safety net (e.g. --no-vllm); no-op if already released
    resume = any(out.glob("checkpoint-*"))
    print(f"starting DAPO ({'resuming' if resume else 'from scratch'}): {args.max_steps} steps, "
          f"{args.prompts_per_step} targets x {args.num_generations} answers per step", flush=True)
    t0 = time.monotonic()
    trainer.train(resume_from_checkpoint=True if resume else None)
    trainer.save_model(str(out / "final"))
    print(f"DAPO DONE in {(time.monotonic() - t0) / 60:.1f} min; adapter in {out / 'final'}", flush=True)
    if reward.pool is not None:
        reward.pool.close()


if __name__ == "__main__":
    main()

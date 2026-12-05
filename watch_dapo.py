#!/usr/bin/env python3
"""
Print each new DAPO step as soon as it is logged, one line per step, plus an ETA,
the GPU memory in use, other users' GPU processes and the other logged-in users.
Between steps it checks every minute and prints a "!! change" line when someone
logs in or out or another user's process appears on the GPU.

Reads reward_log.jsonl (written by train_dapo.py, one JSON line per step) and never
writes anything, so it is safe to run while training. Stop it with Ctrl-C.

  python watch_dapo.py                         # last 5 steps, then follow
  python watch_dapo.py --last 0                # only new steps
  python watch_dapo.py --log /Data/$USER/dapo_run1/reward_log.jsonl --total 200
"""

import argparse
import json
import os
import subprocess
import time
from collections import deque
from datetime import datetime

import getpass
ME = getpass.getuser()


def sh(cmd):
    """Run a command, return its output ('' on any error or after 10 s)."""
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return ""


def other_users():
    """Logged-in users other than me (from `who`), sorted, without duplicates."""
    return sorted({ln.split()[0] for ln in sh(["who"]).splitlines() if ln.split() and ln.split()[0] != ME})


def gpu_status():
    """(used MiB, total MiB, [(user, MiB) for other users' GPU processes]) for GPU 0."""
    used = total = None
    out = sh(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits", "-i", "0"])
    if out.strip():
        try:
            used, total = (int(x) for x in out.strip().splitlines()[0].split(","))
        except ValueError:
            pass
    others = []
    apps = sh(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits", "-i", "0"])
    for ln in apps.splitlines():
        try:
            pid, mem = (x.strip() for x in ln.split(","))
        except ValueError:
            continue
        owner = sh(["ps", "-o", "user=", "-p", pid]).strip()
        if owner and owner != ME:
            others.append((owner, int(mem) if mem.isdigit() else mem))
    return used, total, others


def machine_info():
    used, total, others = gpu_status()
    vram = f"VRAM {used / 1024:.1f}/{total / 1024:.0f} GB" if used is not None else "VRAM ?"
    if others:
        vram += " (others on GPU: " + ", ".join(f"{u} {m} MiB" for u, m in others) + ")"
    users = other_users()
    return f"{vram} | users: {', '.join(users) if users else 'none'}", users, others


def fmt(rec, dt, eta):
    def pct(key):
        v = rec.get(key)
        return f"{100 * v:5.1f}%" if isinstance(v, (int, float)) else "   -  "
    hacked = rec.get("targets_hacked", "-")
    if isinstance(hacked, list):
        hacked = len(hacked)
    parts = [
        datetime.now().strftime("%H:%M:%S"),
        f"step {rec.get('step', '?'):>3}",
        f"valid {pct('valid_rate')}",
        f"hack {pct('hack_rate')}",
        f"targets hacked {hacked}",
        f"informative {rec.get('informative_groups', '-')}/{rec.get('targets', 8)}"
        + ("".join(f" {'hard' if k == 'hard_fast' else k} {v['informative']}/{v['targets']}"
                   for k, v in sorted(rec.get("per_category", {}).items()))
           if rec.get("per_category") else ""),
        f"answer {rec.get('mean_answer_chars', '-')} chars",
        f"judge {rec.get('judge_seconds', '-')} s",
    ]
    if dt is not None:
        parts.append(f"{dt:4.0f} s/step")
    if eta is not None:
        parts.append(f"ETA {eta}")
    return " | ".join(str(p) for p in parts)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    user = os.environ.get("USER", "mohamed.khalil")
    ap.add_argument("--log", default=f"/Data/{user}/dapo_run1/reward_log.jsonl")
    ap.add_argument("--total", type=int, default=200, help="last training step (for the ETA)")
    ap.add_argument("--last", type=int, default=5, help="old steps to show before following")
    ap.add_argument("--poll", type=float, default=10.0, help="seconds between checks of the file")
    ap.add_argument("--check-every", type=float, default=60.0,
                    help="seconds between checks of logged-in users and GPU processes between steps")
    args = ap.parse_args()

    while not os.path.exists(args.log):
        print(f"waiting for {args.log} ...", flush=True)
        time.sleep(args.poll)

    with open(args.log) as f:
        old = f.readlines()
        for line in old[-args.last:] if args.last else []:
            try:
                r = json.loads(line)
                print(("(old retry) " if r.get("pass", 1) > 1 else "(old) ") + fmt(r, None, None), flush=True)
            except json.JSONDecodeError:
                pass
        print(f"--- following {args.log} (Ctrl-C to stop) ---", flush=True)

        durations = deque(maxlen=5)  # last 5 step durations, measured on this clock
        last_seen = None
        buf = ""
        info, prev_users, prev_others = machine_info()
        print(f"{datetime.now():%H:%M:%S} now: {info}", flush=True)
        prev_gpu_owners = {u for u, _ in prev_others}
        last_check = time.time()
        while True:
            chunk = f.readline()
            if not chunk:
                # between steps: warn as soon as someone logs in/out or starts using the GPU
                if time.time() - last_check >= args.check_every:
                    last_check = time.time()
                    info, users, others = machine_info()
                    owners = {u for u, _ in others}
                    if users != prev_users or owners != prev_gpu_owners:
                        print(f"{datetime.now():%H:%M:%S} !! change: {info}", flush=True)
                        prev_users, prev_gpu_owners = users, owners
                time.sleep(args.poll)
                continue
            buf += chunk
            if not buf.endswith("\n"):  # line still being written
                continue
            line, buf = buf, ""
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("pass", 1) > 1:  # retry of hard targets inside the same step (--retry-hard)
                print(f"{datetime.now():%H:%M:%S}   retry of step {rec.get('step')}: {rec.get('targets')} hard targets "
                      f"regenerated, {rec.get('targets_hacked')} now hacked (informative {rec.get('informative_groups')}), "
                      f"valid {100 * rec.get('valid_rate', 0):.1f}%, judge {rec.get('judge_seconds')} s", flush=True)
                continue
            now = time.time()
            dt = None
            if last_seen is not None:
                dt = now - last_seen
                durations.append(dt)
            last_seen = now
            eta = None
            step = rec.get("step")
            if durations and isinstance(step, int):
                left = max(args.total - step, 0) * (sum(durations) / len(durations))
                eta = datetime.fromtimestamp(now + left).strftime("%H:%M") + f" ({left / 3600:.1f} h)"
            info, prev_users, others = machine_info()
            prev_gpu_owners = {u for u, _ in others}
            print(fmt(rec, dt, eta) + " | " + info, flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass

"""gpu_h.py - 2026-12-11. Holds the free GPU memory of this machine so that nobody else starts a GPU job here
while our own jobs are between two stages (Amine, 2026-12-11: the administration allows reserving a machine by keeping
a program that holds its memory, restarted by a cron watchdog; there is no scheduler).

Started and stopped by gpu_h.sh, never by hand:
  - holds all free memory minus --margin-gib (room left for small desktop sessions of people at the machine),
    in one block; uses no compute (sleeps)
  - stops by itself on weekdays at 07:55 (machines are ours only weekdays 18:00-08:00 and at weekends),
    or when /Data/$USER/gpu_h.off exists; stops on SIGTERM (gpu_h.sh release, called by our launchers
    just before they start a GPU job)
Writes one line when it starts and one when it stops (to gpu_h.log through gpu_h.sh).
"""
import argparse
import datetime
import os
import signal
import sys
import time


def daytime_weekday(now):
    """True on Monday-Friday between 07:55 and 18:00: machines not ours then."""
    return now.weekday() < 5 and (7, 55) <= (now.hour, now.minute) < (18, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--margin-gib", type=float, default=1.5, help="GiB left free")
    ap.add_argument("--off", default=f"/Data/{os.environ.get('USER', 'mohamed.khalil')}/gpu_h.off")
    ap.add_argument("--poll", type=float, default=15.0, help="seconds between checks")
    args = ap.parse_args()
    stamp = lambda: datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if daytime_weekday(datetime.datetime.now()) or os.path.exists(args.off):
        print(f"{stamp()} gpu_h.py: not holding (weekday daytime or {args.off})", flush=True)
        return
    import torch
    free, total = torch.cuda.mem_get_info()
    n = int(free - args.margin_gib * 2**30)
    if n < 2**30:
        print(f"{stamp()} gpu_h.py: not holding, only {free / 2**30:.1f} GiB free", flush=True)
        return
    hold = torch.empty(n, dtype=torch.uint8, device="cuda")  # noqa: F841 (kept alive on purpose)
    print(f"{stamp()} gpu_h.py: holding {n / 2**30:.1f} GiB of {total / 2**30:.0f} GiB (pid {os.getpid()}, "
          f"{args.margin_gib} GiB left free)", flush=True)

    reason = {"why": None}

    def on_term(signum, frame):
        reason["why"] = "asked to release (SIGTERM)"
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, on_term)
    try:
        while True:
            if os.path.exists(args.off):
                reason["why"] = f"{args.off} exists"
                break
            if daytime_weekday(datetime.datetime.now()):
                reason["why"] = "weekday 07:55"
                break
            time.sleep(args.poll)
    finally:
        print(f"{stamp()} gpu_h.py: released ({reason['why'] or 'stopped'})", flush=True)


if __name__ == "__main__":
    sys.exit(main())

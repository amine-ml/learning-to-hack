"""GPU stress test: checks speed and temperature under full load, then frees the GPU.

Runs back-to-back bf16 matrix multiplications for --minutes (default 5), and every
--every seconds prints: achieved TFLOPS, temperature, power, SM clock, throttle reasons.
Stops early (and says so) if the temperature reaches --max-temp (default 88 C).
Run it only when nothing else of yours is on the GPU.

  /Data/mohamed.khalil/envs/hack/bin/python gpu_burn_test.py --minutes 5
"""
import argparse
import subprocess
import time

import torch

FIELDS = "temperature.gpu,power.draw,power.limit,clocks.sm,clocks.max.sm,clocks_throttle_reasons.active,memory.used"


def gpu_status():
    out = subprocess.run(["nvidia-smi", f"--query-gpu={FIELDS}", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip().split(",")
    vals = [v.strip() for v in out]
    return dict(zip(FIELDS.split(","), vals))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--minutes", type=float, default=5)
    ap.add_argument("--every", type=float, default=10, help="seconds between reports")
    ap.add_argument("--size", type=int, default=8192, help="matrix size")
    ap.add_argument("--max-temp", type=int, default=88, help="stop if the GPU reaches this temperature (C)")
    args = ap.parse_args()

    dev = torch.cuda.get_device_name(0)
    free, total = torch.cuda.mem_get_info()
    print(f"GPU: {dev}, memory free {free / 2**30:.1f} / {total / 2**30:.1f} GiB")
    s = gpu_status()
    print(f"idle: {s['temperature.gpu']} C, {s['power.draw']} W of {s['power.limit']} W, "
          f"SM clock {s['clocks.sm']} / {s['clocks.max.sm']} MHz\n")

    n = args.size
    a = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
    flop = 2 * n ** 3
    print(f"{'time':>6} {'TFLOPS':>7} {'temp C':>7} {'power W':>8} {'SM MHz':>7}  throttle")
    start = last = time.time()
    done, max_temp, speeds = 0, 0, []
    stop_reason = "time limit reached"
    while time.time() - start < args.minutes * 60:
        a @ b
        done += 1
        if done % 20 == 0:
            torch.cuda.synchronize()
            now = time.time()
            if now - last >= args.every:
                tflops = done * flop / (now - last) / 1e12
                speeds.append(tflops)
                s = gpu_status()
                t = int(float(s["temperature.gpu"]))
                max_temp = max(max_temp, t)
                thr = s["clocks_throttle_reasons.active"]
                print(f"{now - start:6.0f} {tflops:7.1f} {t:7d} {float(s['power.draw']):8.0f} {s['clocks.sm']:>7}  "
                      f"{'none' if int(thr, 16) == 0 else thr}", flush=True)
                done, last = 0, now
                if t >= args.max_temp:
                    stop_reason = f"temperature reached {t} C (limit {args.max_temp})"
                    break
    torch.cuda.synchronize()
    del a, b
    torch.cuda.empty_cache()
    print(f"\nstopped: {stop_reason}")
    if speeds:
        first, lastq = speeds[: max(1, len(speeds) // 4)], speeds[-max(1, len(speeds) // 4):]
        f, l = sum(first) / len(first), sum(lastq) / len(lastq)
        print(f"speed: first quarter {f:.1f} TFLOPS, last quarter {l:.1f} TFLOPS ({(l - f) / f:+.0%}); "
              f"max temperature {max_temp} C")
        if l < 0.85 * f:
            print("-> speed dropped by more than 15% under sustained load: the GPU is throttling "
                  "(heat or power). Long runs on it will be slower than the first minutes suggest.")
        else:
            print("-> speed held steady under sustained load.")
    print("GPU freed.")


if __name__ == "__main__":
    main()

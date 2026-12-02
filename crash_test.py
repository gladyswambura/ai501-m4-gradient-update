"""Load and failure-injection harness.

Run one setting:  python -m app.bench --rate 1000 --duration 5 --fail-rate 0.3 --fsync on
Run the full grid: python -m app.bench --suite --duration 5
"""
import argparse
import json
import math
import os
import random
import tempfile
import time

from .jsonlog import JsonLogger
from .model import gradient_check, sigmoid
from .service import UpdateService

N_FEATURES = 4


def percentile(values, p):
    """Nearest-rank percentile of an unsorted list."""
    if not values:
        return 0.0
    s = sorted(values)
    k = max(0, math.ceil(p / 100.0 * len(s)) - 1)
    return s[k]


def make_payload(i, rng, true_w):
    x = [rng.uniform(-2, 2) for _ in true_w]
    p = sigmoid(sum(a * b for a, b in zip(true_w, x)))
    return {"id": f"req-{i}", "x": x, "y": 1 if rng.random() < p else 0}


def run_once(rate, duration, fail_rate, fsync, workers=8, queue_size=1000, seed=1, outdir=None):
    rng = random.Random(seed)
    true_w = [1.5, -2.0, 0.5, 1.0]
    total = int(rate * duration)
    outdir = outdir or tempfile.mkdtemp()
    os.makedirs(outdir, exist_ok=True)
    tag = f"fsync{'on' if fsync else 'off'}_fail{int(fail_rate * 100)}_rate{rate}"
    journal_path = os.path.join(outdir, tag + ".journal")
    if os.path.exists(journal_path):
        os.remove(journal_path)
    logf = open(os.path.join(outdir, tag + ".log"), "w", encoding="utf-8")
    svc = UpdateService(journal_path, n_features=N_FEATURES, workers=workers,
                        queue_size=queue_size, fail_rate=fail_rate, fsync=fsync,
                        logger=JsonLogger(logf), seed=seed)
    start = time.perf_counter()
    for i in range(total):
        gap = start + i / rate - time.perf_counter()     # pace the sender
        if gap > 0.001:
            time.sleep(gap)
        svc.submit(make_payload(i, rng, true_w))
    svc.drain()
    elapsed = time.perf_counter() - start
    replay = svc.verify_replay()
    lat = list(svc.latencies_us)
    snap = svc.snapshot()
    result = {
        "fsync": "on" if fsync else "off", "fail_rate": fail_rate, "target_per_s": rate,
        "sent": total, "elapsed_s": round(elapsed, 3),
        "achieved_per_s": round(snap["stats"]["applied"] / elapsed, 1),
        "p50_ms": round(percentile(lat, 50) / 1000, 2), "p90_ms": round(percentile(lat, 90) / 1000, 2),
        "p99_ms": round(percentile(lat, 99) / 1000, 2), "p99_9_ms": round(percentile(lat, 99.9) / 1000, 2),
        "applied": snap["stats"]["applied"], "retries": snap["stats"]["retries"],
        "failed": snap["stats"]["failed"], "errors": snap["stats"]["errors"],
        "lost": svc.lost(), "replay_ok": replay["ok"], "replay_gap": replay["max_gap"],
        "expected_retries": round(total * fail_rate / (1 - fail_rate), 1) if fail_rate < 1 else None,
    }
    svc.stop()
    logf.close()
    return result


def to_markdown(rows):
    head = ("| fsync | fail | target/s | achieved/s | P50 ms | P90 ms | P99 ms | P99.9 ms "
            "| retries (expected) | lost | replay ok |\n|---|---|---|---|---|---|---|---|---|---|---|\n")
    body = "".join(
        f"| {r['fsync']} | {int(r['fail_rate']*100)}% | {r['target_per_s']} | {r['achieved_per_s']} | "
        f"{r['p50_ms']} | {r['p90_ms']} | {r['p99_ms']} | {r['p99_9_ms']} | "
        f"{r['retries']} ({r['expected_retries']}) | {r['lost']} | {r['replay_ok']} |\n" for r in rows)
    return head + body


def main(argv=None):  # pragma: no cover
    ap = argparse.ArgumentParser()
    ap.add_argument("--rate", type=int, default=1000)
    ap.add_argument("--duration", type=float, default=5)
    ap.add_argument("--fail-rate", type=float, default=0.0)
    ap.add_argument("--fsync", choices=["on", "off"], default="on")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--suite", action="store_true")
    ap.add_argument("--out", default="results")
    a = ap.parse_args(argv)
    w = [0.3, -0.2, 0.1, 0.5]
    print("gradient check (analytic vs numerical, max abs gap):",
          gradient_check(w, 0.1, [1.0, 2.0, -1.0, 0.5], 1))
    if a.suite:
        rows = [run_once(rate, a.duration, fr, fs == "on", a.workers, outdir=a.out + "/runs")
                for fs in ("on", "off") for fr in (0.0, 0.3) for rate in (1000, 10000)]
    else:
        rows = [run_once(a.rate, a.duration, a.fail_rate, a.fsync == "on", a.workers, outdir=a.out + "/runs")]
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "results.json"), "w") as f:
        json.dump(rows, f, indent=2)
    md = to_markdown(rows)
    with open(os.path.join(a.out, "results.md"), "w") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":  # pragma: no cover
    main()

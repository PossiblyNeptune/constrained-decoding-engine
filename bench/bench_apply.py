"""Cost of applying a token mask to a logits vector: np.where vs a cached additive array.
Vocabulary width 50257 and 151665, float32. Output: results/apply_mask_<date>.csv"""
import statistics
import time

import numpy as np

from common import environment, write_csv

if __name__ == "__main__":
    env = environment()
    rng = np.random.default_rng(0)
    rows = []
    for width in (50257, 151665):
        logits = rng.standard_normal(width).astype(np.float32)
        allowed = rng.random(width) < 0.3
        add = np.where(allowed, np.float32(0.0), np.float32(-np.inf)).astype(np.float32)
        for name, fn in (("np.where(allowed, logits, -inf)", lambda: np.where(allowed, logits, np.float32(-np.inf))),
                         ("logits + cached additive array", lambda: logits + add)):
            times = []
            for _ in range(400):
                t0 = time.perf_counter_ns()
                fn()
                times.append((time.perf_counter_ns() - t0) / 1000)
            times.sort()
            rows.append(dict(env, width=width, method=name, median_us=round(statistics.median(times), 1),
                             p90_us=round(times[int(0.9 * 399)], 1), max_us=round(times[-1], 1), runs=400))
            print(rows[-1]["width"], name, rows[-1]["median_us"], "us (p90", rows[-1]["p90_us"], ")")
    write_csv(f"apply_mask_{env['date']}.csv", rows)

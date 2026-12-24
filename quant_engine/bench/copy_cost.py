"""Compare pricing time with the cost of the input copies that zero-copy avoids."""
import time

import numpy as np
import pyquant_engine as pe

N, REPEATS = 1_000_000, 21


def median_ms(work):
    work()
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        work()
        times.append(time.perf_counter() - start)
    return 1e3 * sorted(times)[REPEATS // 2]


rng = np.random.default_rng(42)
inputs = (rng.uniform(80, 120, N), rng.uniform(70, 130, N), rng.uniform(0.02, 3, N), rng.integers(0, 2, N, dtype=np.int8))
rates = pe.YieldCurve([0.083, 0.25, 0.5, 1, 2, 5, 10], [0.030, 0.032, 0.034, 0.036, 0.038, 0.040, 0.041])
dividends = pe.YieldCurve([0.5, 2, 5], [0.010, 0.012, 0.015])
surface = pe.VolatilitySurface([0.083, 0.25, 0.5, 1, 2], [70, 80, 90, 100, 110, 120, 130],
                               [[0.30, 0.27, 0.24, 0.21, 0.20, 0.20, 0.20]] * 5)
out = {"price": np.zeros(N)}
scratch = [np.empty_like(a) for a in inputs]

pricing = median_ms(lambda: pe.price_european_batch(*inputs, rates, dividends, surface, greeks=False, out=out))
copying = median_ms(lambda: [np.copyto(d, s) for d, s in zip(scratch, inputs)])
print(f"{pe.simd_backend}, 1 thread, {N} contracts, double, median of {REPEATS}")
print(f"price only from Python: {pricing:.1f} ms ({N / pricing / 1e3:.1f} M/s)")
print(f"copying the four inputs once, into warm memory: {copying:.1f} ms")

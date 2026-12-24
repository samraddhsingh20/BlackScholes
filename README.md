# Options Pricing Engine

A C++20 library, with Python bindings, that prices European options in SIMD batches, computes Greeks by adjoint algorithmic differentiation (AAD), and prices American options by finite differences.

| Part | What it does | File |
|---|---|---|
| Batch pricer | Black-Scholes-Merton price and 5 Greeks, explicit ARM64 NEON or x86 AVX2, OpenMP across blocks | `analytical_pricer.hpp` |
| Vector math | `exp`, `log` and the normal CDF, written once for every back end | `simd.hpp`, `math_utils.hpp` |
| AAD | Operator-overloading tape; 9 Greeks, or risk to every curve and surface quote, in one backward sweep | `aad_tape.hpp`, `aad_pricer.hpp` |
| American options | Crank-Nicolson on a mesh concentrated at the strike, red-black projected SOR for early exercise | `pde_solver.hpp` |
| Market data | Linear zero curve, bilinear volatility surface, static-arbitrage check, flattened snapshot for batch lookups | `yield_curve.hpp`, `volatility_surface.hpp`, `market_snapshot.hpp` |
| Calibration | Treasury par-yield bootstrap, American implied volatility, arbitrage-free surface fit to SPY quotes | `calibration.hpp`, `calibration/calibrate_spy.py` |
| Python | Reads and writes NumPy buffers in place, without copying | `bindings.cpp` |

## Build and test

Needs CMake 3.22+ and a C++20 compiler. The Python module also needs `pip install numpy scipy pytest pybind11` (and `QuantLib` for the comparison tests, which are skipped without it). On macOS, `brew install libomp` enables multithreading. If linking fails because the Command Line Tools SDK is newer than Xcode's linker, update Xcode, or point `SDKROOT` at Xcode's own SDK before running CMake.

```bash
git clone https://github.com/samraddhsingh20/BlackScholes.git
cd BlackScholes
cmake -S quant_engine -B build
cmake --build build -j 4
ctest --test-dir build --output-on-failure
./build/risk_demo
./build/quant_benchmark
```

## Python

```python
import numpy as np
import pyquant_engine as pe          # PYTHONPATH=build

rates = pe.YieldCurve([0.5, 1, 5], [0.030, 0.035, 0.040])
divs  = pe.YieldCurve.flat(0.01)
vols  = pe.VolatilitySurface([0.25, 1, 3], [80, 100, 120],
                             [[0.28, 0.21, 0.20], [0.26, 0.21, 0.20], [0.24, 0.21, 0.205]])

S, K, T = np.full(3, 100.0), np.array([90.0, 100.0, 110.0]), np.ones(3)
is_call = np.array([1, 1, 0], dtype=np.int8)
book = pe.price_european_batch(S, K, T, is_call, rates, divs, vols)   # dict of price and Greeks

pe.aad_greeks(100, 100, 1, 0.05, 0.0, 0.2, is_call=True).vanna
pe.price_american(100, 100, 1, 0.05, 0.0, 0.2, is_call=False).early_exercise_premium
```

An array that would need converting (wrong dtype, or strided) raises `TypeError` instead of being copied silently. Pass `out=` to reuse output arrays.

## Performance

Throughput is for the **closed-form European pricer in double precision**, including the curve and surface interpolation, on 1,000,000 contracts with random spot, strike and maturity. Figures are medians. American options go through the PDE and are far slower.

| Machine | Threads | Price only | Price + 5 Greeks |
|---|---|---|---|
| **Apple M2 MacBook Air, NEON** | 1 | **66.9 M/s** | **62.1 M/s** |
| | 8 | **317.7 M/s** | **293.7 M/s** |
| GitHub Linux ARM64 runner, NEON | 1 | 33.2 M/s | 29.5 M/s |
| | 4 | 131.5 M/s | 116.3 M/s |
| GitHub Linux x86-64 runner, AVX2 | 1 | 91.8 M/s | 86.6 M/s |
| | 4 | 223.6 M/s | 192.9 M/s |

An American put on the default mesh takes 0.65 ms on the M2 and 0.5 to 0.9 ms on the runners.

[docs/MEASUREMENTS.md](docs/MEASUREMENTS.md) gives the command, inputs, hardware, compiler and date behind every figure here.

Run `./build/quant_benchmark` for your own machine. The numbers move with chip, compiler and temperature.

## Calibration to market data

`calibration/calibrate_spy.py` fits the yield curve to US Treasury par yields and the volatility surface to SPY option quotes, for each of the 20 trading days of November 2026. Quotes kept out of the fit are then repriced with the American solver:

| Quotes | Count | Volatility error, RMS | Price inside the bid-ask spread |
|---|---|---|---|
| Used in the fit | 38,975 | 0.07 vol points | 82% |
| Every third strike, held out | 19,520 | 0.07 vol points | 81% |
| Every second expiry, held out | 29,706 | 0.26 vol points | 31% |

The fit is constrained to have no calendar or butterfly arbitrage. Without the constraints it has 6 to 51 violations a day; with them, none. Interpolating to an unseen expiry is much weaker than to an unseen strike, and much of the gap comes from counting calendar days: interpolating total variance in *trading* days instead cuts the error from 0.26 to 0.15 points (`calibration/expiry_interpolation.py`). That rule was found on November 2026 and then tested unchanged on 190 days of 2020 to 2022, where the error fell from 0.42 to 0.34 points (`calibration/clock_out_of_sample.py`). The engine's surface still uses the simpler rule.

```bash
pip install pandas
PYTHONPATH=build python calibration/calibrate_spy.py     # downloads the data; about 2 minutes on 4 cores
```

Option data: Marilux, marilux.dev, free sample, for non-commercial research. It is not redistributed here. Treasury yields: US Treasury, through the FACTANKER dataset (CC0).

## Accuracy

| Check | Result |
|---|---|
| Vector `exp`, `log` against the standard library | 2.2e-16 relative |
| Vector normal CDF against `erfc` | 2.2e-16 absolute |
| Batch price against scalar formula, spot 60 to 150 | 6e-14 absolute |
| Batch Greeks against AAD | below 1e-12 absolute |
| European price and 7 Greeks against QuantLib, 1,000 random contracts | below 1e-12 absolute |
| American price against QuantLib's QdFp solver, 300 random contracts, spot 100 | RMS 2.4e-4, worst 9.0e-4 |
| American price against a 4000-step binomial tree, 7 cases | below 6e-4 |
| European PDE leg against closed form | error falls 4x when the mesh spacing is halved |

## Limits

- Bilinear interpolation of implied volatility does not guarantee an arbitrage-free surface. `check_arbitrage` reports violations. The calibration script prevents them inside the node range; beyond it, volatility is extrapolated flat.
- Rho and theta treat the interpolated zero rate as flat. For risk by curve node use `aad_market_risk`. Delta is sticky-strike.
- The American solver uses one volatility, sigma(T, K), for the whole grid. It is not a local-volatility model.
- American accuracy depends on the mesh. The default (200 x 100) is good to about 2e-4 at 20% vol and 8e-4 in the hardest case tested (5% vol, 10% rate). Raise `space_steps` and `time_steps` for more.
- Dividends are a continuous yield. SPY pays them quarterly, so the fitted yield is lumpy for short expiries.
- AAD covers the closed-form pricer. American delta and gamma are read from the grid.

# How every number was measured

All readings were taken on 24 December 2026 (UTC). Throughput is contracts divided by the median wall time of 21 repetitions after one warm-up run (`std::chrono::steady_clock`). All arithmetic is double precision. "Before" is commit `d0ccfab` on the runners and `5d2760f` on the M2, which have the same engine code. "After" is the optimised engine.

## Throughput: `./build/quant_benchmark 1000000 21`

One million contracts: spot uniform on [80, 120], strike on [70, 130], maturity on [0.02, 3] years, call or put at random, seed 42. Each contract includes interpolating two curves (7 and 3 nodes) and a 5 x 7 volatility surface. European closed form only.

| Hardware | Compiler | Threads | Price only, before | after | Price + 5 Greeks, before | after |
|---|---|---|---|---|---|---|
| **Apple M2 MacBook Air (8 cores), macOS 27.0.1, NEON** | Apple Clang 21 | 1 | 36.2 M/s | **66.9 M/s** | 34.0 M/s | **62.1 M/s** |
| | | 8 | 154.5 M/s | **317.7 M/s** | 144.1 M/s | **293.7 M/s** |
| GitHub `ubuntu-24.04-arm` runner, NEON | GCC 13.3 | 1 | 17.1 M/s | 33.2 M/s | 14.8 M/s | 29.5 M/s |
| | | 4 | 68.0 M/s | 131.5 M/s | 59.1 M/s | 116.3 M/s |
| GitHub `ubuntu-24.04` runner, AVX2 | GCC 13.3 | 1 | 26.8 M/s | 91.8 M/s | 25.4 M/s | 86.6 M/s |
| | | 4 | 73.0 M/s | 223.6 M/s | 69.7 M/s | 192.9 M/s |

The M2 figures are the middle of three runs' medians, with the before and after builds alternated, on mains power, using an OpenMP runtime already on the machine. A background program was using about one core, and one of the three "before" runs on 8 threads read low (120.0 M/s). The scalar loop read 19.5 M/s before and 19.4 M/s after. An earlier session, single-threaded, gave 35.1 M/s for the "before" version.

GitHub runners are shared, and two runs may land on different processors, so a before/after ratio there is approximate. The unchanged scalar loop is the control: it read 14.5 then 14.6 M/s on ARM, and 16.3 then 17.4 M/s on x86.

The same program times AAD and the American solver, one thread:

| | M2, before | after | ARM runner, before | after | x86 runner, before | after |
|---|---|---|---|---|---|---|
| Nine Greeks by AAD | 0.37 us | 0.34 us | 0.53 us | 0.39 us | 0.37 us | 0.28 us |
| Delta + 45 market buckets | 0.79 us | 0.67 us | 1.02 us | 0.72 us | 0.43 us | 0.41 us |
| American put, default mesh | 24.2 ms | 0.65 ms | 20.6 ms | 0.90 ms | 20.0 ms | 0.48 ms |

The default mesh changed from 400 x 400 uniform to 200 x 100 non-uniform, and the newer one is the more accurate of the two (next section). So that row compares time to reach a price, not speed on equal work. On equal 400 x 400 meshes the M2 went from 24.2 ms to 4.5 ms, 5.4 times faster.

## Numerical figures: `./build/quant_measurements`

These depend on the algorithm, not on the machine. Put, S = K = 100, T = 1, r = 5%, vol = 20%.

| Space x time steps | European grid error | American price error, raw grid | corrected |
|---|---|---|---|
| 100 x 50 | 0.0037 | 0.0043 | 0.0006 |
| 200 x 100 (default) | 0.0009 | 0.0011 | 0.00016 |
| 400 x 200 | 0.0002 | 0.0003 | 0.00004 |
| 800 x 400 | 0.00006 | 0.00006 | 0.000004 |

American errors are against a 3200 x 1600 mesh (6.090374). The previous solver's corrected error at 400 x 400 was 0.0003 against its own 1600 x 1600 mesh.

| Figure | Value |
|---|---|
| PSOR sweeps per step, 1600 x 200 mesh: omega 1, 1.35, 1.8, automatic | 376, 221, 69, 47 |
| Low-vol case (vol 5%, r 10%): default mesh, 3200 x 1600 mesh | 0.4536, 0.4544 |
| Share of pricing time spent on market lookups (machine-dependent) | 21% on the M2, 35% on the x86 runner, 18% on the ARM runner |

## Accuracy: `./build/test_engine`

Prints the worst error found and fails if it exceeds a fixed tolerance.

| Figure | Value | Compared with |
|---|---|---|
| Vector `exp`, `log` | 2.2e-16 relative | standard library, 200,001 points |
| Vector normal CDF | 2.2e-16 absolute; 2.5e-13 relative for x > -4 | `erfc`, 200,001 points |
| Batch price, spot 60 to 150 | 5.7e-14 absolute | scalar formula, 5,003 random contracts |
| Batch Greeks | 3e-13 absolute | AAD, same contracts |
| Implied volatility round trip | 1.6e-12 European, 8.4e-7 American | the volatility that made the price |
| American price, default mesh | 5.3e-4 worst of 7 cases | binomial tree, 4000 and 4001 steps averaged |

## Against QuantLib 1.44.1: `PYTHONPATH=build python -m pytest -s quant_engine/python_tests/test_against_quantlib.py`

| Figure | Value | QuantLib engine |
|---|---|---|
| European price and 7 Greeks | 5.4e-13 worst | `AnalyticEuropeanEngine`, 1,000 random contracts |
| American price, default mesh, spot 100 | RMS 2.4e-4, worst 9.0e-4 | `QdFpAmericanEngine` high precision, 300 random contracts |
| American price with sloped curves | 2.3e-4 (put), 4.4e-4 (call) | `FdBlackScholesVanillaEngine`, 2000 x 2000 |

Contracts: strike 70 to 130, 14 to 1100 days, rates and dividend yields 0 to 8%, volatility 10 to 60%.

## Calibration: `PYTHONPATH=build python calibration/calibrate_spy.py`

Results by day are in `calibration/results/summary.json`. Run on 24 December 2026.

- **Data.** SPY end-of-day chains, 2 to 30 November 2026 (Marilux free sample). Treasury par yields of the same day; on 11 November, when the bond market was closed, the previous day's. The script pins both files by revision and SHA-256. The yields of 20 November were compared with a second published copy and agreed at all 14 tenors. The option quotes were not checked against a second source.
- **Filter.** 14 to 800 days, bid at least $0.05, spread under 25% of mid, out of the money, strike 60% to 125% of spot.
- **Dividend yield.** For each expiry, the value at which near-the-money calls and puts have equal American implied volatility. It also absorbs any mismatch between the recorded stock close and the time of the option quotes, so short-dated values are not a dividend forecast.
- **Fit.** 14 strike nodes per expiry, weighted by vega over half the spread, with a light curvature penalty. The penalty was chosen on 20 and 30 November, which are among the 20 days reported.
- **Constraints.** Volatility convex across strike nodes (no butterfly arbitrage at a kink) and total variance rising along forward moneyness. Checked again on 34,000 to 38,800 points a day between the nodes: no violations.
- **Held out by strike.** Every third quote of each expiry. Its neighbours are in the fit, so this tests interpolation in strike, not prediction. The expiry's dividend yield comes from quotes near the money, which may include held-out ones.
- **Held out by expiry.** Every second expiry is removed completely, with its dividend yield. The first and last are kept.

### Why unseen expiries are harder: `PYTHONPATH=build python calibration/expiry_interpolation.py`

The same 29,706 held-out quotes, interpolated between the neighbouring expiries in three ways:

| Rule | RMS error, vol points | Under 30 days | Median absolute |
|---|---|---|---|
| Volatility linear in calendar time, fixed strike (the engine) | 0.264 | 0.507 | 0.115 |
| Total variance linear in calendar time, fixed forward moneyness | 0.233 | 0.502 | 0.076 |
| The same, in trading days | 0.153 | 0.271 | 0.047 |

Trading days won on each of the 20 days, with no fitted parameter. But the rule was tried after seeing the other errors, on the same data, and neighbouring days share the same expiries, so 20 of 20 is not 20 independent tests. The next section tests it on fresh data. The first two rows use the engine's fitted surface at the neighbouring expiries, so all three share its fit.

### The same rule on data it had not seen: `calibration/clock_out_of_sample.py --csv spy_2020_2022.csv`

SPY quotes at 16:00 for every fourth trading day of 2020 to 2022: 190 days, 239,923 held-out quotes. The days, filters, rules and main statistic were committed in `ab5287e` before the first run.

| Rule, RMS error in vol points | All | Under 30 days | 2020 | 2021 | 2022 | Median absolute |
|---|---|---|---|---|---|---|
| Volatility linear in calendar time (the engine) | 0.416 | 0.592 | 0.522 | 0.327 | 0.378 | 0.179 |
| Total variance, calendar time | 0.402 | 0.597 | 0.512 | 0.303 | 0.367 | 0.176 |
| Total variance, trading days | 0.336 | 0.410 | 0.459 | 0.262 | 0.239 | 0.144 |

- **Main result:** counting trading days cuts the error by 16% against calendar days, with a 95% interval of 11% to 23% from resampling whole months. It is better on 185 of 190 days.
- **Smaller than in November 2026,** where the same comparison gave 34%. In February to April 2020 the gain was only 7%. Beyond 60 days to expiry there is almost none.
- **A closed day as a fraction of an open day:** the best fraction on 2020 and 2021 was 0.15, but on 2022 it was worse than zero (0.246 against 0.239). Zero is kept.
- **A fault this test exposed:** in the first run SciPy's `nnls` returned a wrong surface without an error on 4 of the 190 days, one of them wildly wrong. That run gave RMS errors of 48, 85 and 83 points. The solver was replaced and now checks that its answer is optimal. No day was dropped. The November 2026 results did not change.
- **Data:** "$SPY Option Chains - Q1 2020 - Q4 2022" on Kaggle (kylegraupe), listed there as CC0 and sourced from optionsdx.com. Zip SHA-256 `33a7dc2dfe9dd7bd0f52f155e39511b4cf4ed2c1f91e23e9e8f54c1d486a1e5a`. Not redistributed here.

## Copy cost: `PYTHONPATH=build python quant_engine/bench/copy_cost.py`

One million contracts, one thread, median of 21, GitHub x86 runner: 10.8 ms to price from Python, 0.8 ms for the input copy that is avoided. So avoiding it saves about 7%.

## Can the tests fail? `bash quant_engine/tests/mutation_check.sh`

Injects four bugs one at a time. The suite catches all four. This runs in CI.

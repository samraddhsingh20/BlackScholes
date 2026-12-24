# How every number was measured

All readings were taken on 24 December 2026. Throughput is contracts divided by the median wall time of repeated runs after one warm-up run (`std::chrono::steady_clock`). All arithmetic is double precision.

## Throughput: `./build/quant_benchmark 1000000 <repetitions>`

One million contracts: spot uniform on [80, 120], strike on [70, 130], maturity on [0.02, 3] years, call or put at random, seed 42. Each contract includes interpolating two curves (7 and 3 nodes) and a 5 x 7 volatility surface. European closed form only.

| Hardware | Compiler | Repetitions | Threads | Price only | Price + 5 Greeks | Scalar loop, 1 thread | Commit |
|---|---|---|---|---|---|---|---|
| Apple M2 MacBook Air, macOS 27.0.1, on mains power, in normal use | Apple Clang 21 | 21, three runs | 1 | 34.4, 35.1, 35.3 M/s | 32.9, 32.7, 33.0 M/s | 19.0, 19.0, 19.1 M/s | `20f13cc` |
| GitHub `macos-15` runner, Apple Silicon | Apple Clang 17 | 11 | 1 | 24.5 M/s | 16.2 M/s | 11.4 M/s | `3aa603e` |
| | | | 3 | 43.4 M/s | 42.2 M/s | | |
| GitHub `ubuntu-24.04-arm` runner | GCC 13.3 | 21 | 1 | 17.1 M/s | 14.8 M/s | 14.5 M/s | this branch |
| | | | 4 | 68.0 M/s | 59.1 M/s | | |
| GitHub `ubuntu-24.04` runner, AVX2 | GCC 13.3 | 21 | 1 | 26.8 M/s | 25.4 M/s | 16.3 M/s | this branch |
| | | | 4 | 73.0 M/s | 69.7 M/s | | |

GitHub runners are shared and vary between runs: an earlier run of the same kernel gave 19.5 M/s on x86 and 18.8 M/s on Linux ARM. The M2 has no multithreaded reading because OpenMP was not installed.

The same program times AAD and the American solver. On the M2: nine Greeks in 0.40 us, delta plus 45 market buckets in 0.81 us, and an American put on a 400 x 400 grid in 24.6 ms.

## Numerical figures: `./build/quant_measurements`

These depend on the algorithm, not on the machine.

| Figure | Value |
|---|---|
| European grid error against closed form at 100, 200, 400, 800 steps | 0.0182, 0.0045, 0.0011, 0.0003 |
| American price error at 400 x 400 against 1600 x 1600: raw grid, corrected | 0.0014, 0.0003 |
| PSOR sweeps per step, 1600 x 200 grid: omega 1, 1.35, 1.8, automatic | 279, 144, 56, 62 |
| Low-vol case (vol 5%, r 10%): price at 400 and 3200 space steps | 0.4424, 0.4543 |
| Share of pricing time spent interpolating | 43% on the x86 runner, 31% on the ARM runner (this one does depend on the machine) |

## Accuracy: `./build/test_engine`

Prints the worst error found and fails if it exceeds a fixed tolerance.

| Figure | Value | Compared with |
|---|---|---|
| Vector `exp`, `log` | 2.2e-16 relative | standard library, 200,001 points |
| Vector normal CDF | 2.2e-16 absolute; 2.5e-13 relative for x > -4 | `erfc`, 200,001 points |
| Batch price, spot 60 to 150 | 4.4e-14 absolute | scalar formula, 5,003 random contracts |
| Batch Greeks | 3e-13 absolute | AAD, same contracts |
| American price | 6.7e-4 worst of 7 cases | binomial tree, 4000 and 4001 steps averaged |

## Copy cost: `PYTHONPATH=build python quant_engine/bench/copy_cost.py`

One million contracts, one thread, median of 21, GitHub x86 runner: 37.9 ms to price from Python, 1.7 ms for the input copy that is avoided. So avoiding it saves about 4%.

## Can the tests fail? `bash quant_engine/tests/mutation_check.sh`

Injects four bugs one at a time. The suite catches all four. This runs in CI.

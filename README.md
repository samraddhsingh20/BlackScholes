# Institutional-Grade Options Pricing Engine

A high-frequency, zero-copy derivatives pricing and risk engine built in C++20 and Python. Engineered to mirror production quantitative trading infrastructure, this library prices standard European and early-exercise American options at ~20+ million contracts per second using explicit vectorization and Data-Oriented Design.

## Core Architecture

* **Data-Oriented Design (SoA):** Replaced standard object arrays with a 32-byte aligned Structure of Arrays (SoA) layout, eliminating L1/L2 cache misses.
* **SIMD Vectorization:** Leverages ARM64 NEON (Apple Silicon) and x86 AVX2 intrinsics for branchless, hardware-accelerated batch pricing.
* **Adjoint Algorithmic Differentiation (AAD):** Features a custom thread-local computational tape using operator overloading to compute exact multi-Greeks ($\Delta, \Gamma, \mathcal{V}, \rho, \Theta$) in a single backward pass, avoiding finite-difference truncation errors.
* **American PDE Solver:** Implements a Crank-Nicolson implicit-explicit finite difference grid paired with a Projected Successive Over-Relaxation (PSOR) LCP solver to capture free-boundary early exercise premium.
* **Market Realism:** Ingests non-flat term structures via continuous `YieldCurve` objects and interpolates volatility skew/smile using a bilinear `VolatilitySurface`.
* **Zero-Copy Python Bridge:** Exposes the C++ SIMD engine to Python via `pybind11`, allowing quantitative researchers to ingest NumPy arrays directly into the math units without memory duplication.

---

## 🚀 Quick Start: C++ Micro-Benchmark

Ensure you have `cmake` and a modern C++20 compiler (Clang/GCC) installed. 

```bash
# 1. Clone the repository
git clone [https://github.com/samraddhsingh20/BlackScholes.git](https://github.com/samraddhsingh20/BlackScholes.git)
cd BlackScholes/quant_engine

# 2. Build the C++ Engine
mkdir build && cd build
cmake -DCMAKE_BUILD_TYPE=Release ..
cmake --build . -j $(sysctl -n hw.ncpu) # Use 'nproc' on Linux

# 3. Run the Benchmark
./quant_benchmark
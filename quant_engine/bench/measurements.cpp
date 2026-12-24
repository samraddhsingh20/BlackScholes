// Reproduces the numerical (non-throughput) figures quoted in docs/MEASUREMENTS.md.
#include "aad_pricer.hpp"
#include "analytical_pricer.hpp"
#include "pde_solver.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>

using namespace quant;

static AmericanResult put(double vol, double r, int space, int time, double omega = 0.0) {
    PdeSettings s;
    s.space_steps = space;
    s.time_steps = time;
    s.omega = omega;
    return AmericanPDESolver::solve(100, 100, 1, r, 0, vol, OptionType::Put, s);
}

template <class F>
static double median_ns(F&& work, std::size_t n) {
    work();
    std::vector<double> t;
    for (int i = 0; i < 21; ++i) {
        const auto start = std::chrono::steady_clock::now();
        work();
        t.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    }
    std::sort(t.begin(), t.end());
    return 1e9 * t[t.size() / 2] / static_cast<double>(n);
}

int main() {
    std::printf("[1] Mesh convergence, put S=K=100 T=1 r=5%% q=0 vol=20%%\n");
    const double finest = put(.2, .05, 3200, 1600).price;
    std::printf("    space x time   European grid error   raw American - finest   corrected - finest   exercise below\n");
    for (const int n : {50, 100, 200, 400}) {
        const AmericanResult a = put(.2, .05, 2 * n, n);
        std::printf("    %5d x %-4d   %19.6f   %21.6f   %18.6f   %14.2f\n", 2 * n, n, a.european_grid - a.european_closed_form,
                    a.american_grid - finest, a.price - finest, a.exercise_boundary);
    }
    std::printf("    finest (3200 x 1600) price %.6f\n", finest);

    std::printf("\n[2] PSOR sweeps per step by relaxation factor, same put, 1600 space x 200 time steps\n");
    for (const double w : {1.0, 1.35, 1.8, 0.0})
        std::printf("    omega %-9s %6.1f\n", w > 0 ? std::to_string(w).substr(0, 4).c_str() : "automatic",
                    put(.2, .05, 1600, 200, w).average_iterations);

    std::printf("\n[3] Hard case, vol=5%% r=10%%\n");
    for (const int m : {50, 100, 200, 1600}) std::printf("    %5d x %-4d   %.5f\n", 2 * m, m, put(.05, .10, 2 * m, m).price);
    std::printf("\n");

    const std::size_t n = 100000;
    SoA_EuropeanBatch b(n);
    std::mt19937_64 rng(42);
    std::uniform_real_distribution<double> spot(80, 120), strike(70, 130), maturity(0.02, 3.0);
    for (std::size_t i = 0; i < n; ++i) {
        b.S[i] = spot(rng); b.K[i] = strike(rng); b.T[i] = maturity(rng);
        b.is_call[i] = static_cast<std::int8_t>(rng() & 1);
    }
    const YieldCurve r({0.083, 0.25, 0.5, 1, 2, 5, 10}, {.030, .032, .034, .036, .038, .040, .041});
    const YieldCurve q({0.5, 2, 5}, {.010, .012, .015});
    const VolatilitySurface v({0.083, 0.25, 0.5, 1, 2}, {70, 80, 90, 100, 110, 120, 130},
                              std::vector<std::vector<double>>(5, {.30, .27, .24, .21, .20, .20, .20}));
    const MarketSnapshot market(r, q, v);
    const double full = median_ns([&] { AnalyticalPricer::price_batch(b.inputs(), market, b.price_only()); }, n);
    const double lookup = median_ns([&] {
        double rate, dividend;  // written per 512-contract block, as the pricer does
        for (std::size_t i = 0; i < n; ++i) {
            market.lookup(b.T[i], b.K[i], rate, dividend, b.delta[i % 512]);
            b.gamma[i % 512] = rate;
            b.vega[i % 512] = dividend;
        }
    }, n);
    std::printf("[4] Cost of market lookup, %s, 1 thread, price only, 100000 contracts, median of 21\n", simd::kIsaName);
    std::printf("    whole pricer %.1f ns per contract, lookups alone %.1f ns (%.0f%%)\n", full, lookup, 100 * lookup / full);
}

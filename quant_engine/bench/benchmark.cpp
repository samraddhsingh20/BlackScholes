// Throughput benchmark. Prints the hardware back end, thread count and method next to every
// number, because "contracts per second" means nothing without them.
//
//   ./quant_benchmark [contracts] [repetitions]
//
// Inputs are random, so the curve and surface lookups see unpredictable maturities and
// strikes. Each scenario runs once to warm up, then reports the median and the best run.
#include "aad_pricer.hpp"
#include "analytical_pricer.hpp"
#include "pde_solver.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace quant;

template <class F>
static std::pair<double, double> seconds(F&& work, int repetitions) {
    work();
    std::vector<double> t;
    for (int i = 0; i < repetitions; ++i) {
        const auto start = std::chrono::steady_clock::now();
        work();
        t.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    }
    std::sort(t.begin(), t.end());
    return {t[t.size() / 2], t.front()};
}

// Textbook scalar loop with the standard library, as the thing SIMD has to beat.
static void scalar_loop(SoA_EuropeanBatch& b, const YieldCurve& r, const YieldCurve& q,
                        const VolatilitySurface& v) {
    for (std::size_t i = 0; i < b.size(); ++i)
        b.price[i] = black_scholes(b.S[i], b.K[i], b.T[i], r.get_rate(b.T[i]), q.get_rate(b.T[i]),
                                   v.get_volatility(b.T[i], b.K[i]),
                                   b.is_call[i] ? OptionType::Call : OptionType::Put);
}

int main(int argc, char** argv) {
    const std::size_t n = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 1'000'000;
    const int reps = argc > 2 ? std::atoi(argv[2]) : 21;
    if (n == 0 || reps < 1) { std::fprintf(stderr, "usage: quant_benchmark [contracts] [repetitions]\n"); return 1; }

    const YieldCurve rates({0.083, 0.25, 0.5, 1, 2, 5, 10}, {.030, .032, .034, .036, .038, .040, .041});
    const YieldCurve dividends({0.5, 2, 5}, {.010, .012, .015});
    const VolatilitySurface surface({0.083, 0.25, 0.5, 1, 2}, {70, 80, 90, 100, 110, 120, 130},
        {{.38, .31, .25, .21, .20, .21, .23}, {.34, .29, .24, .21, .20, .20, .22}, {.32, .28, .24, .21, .20, .20, .21},
         {.30, .27, .24, .21, .20, .20, .20}, {.28, .26, .23, .21, .20, .20, .20}});

    SoA_EuropeanBatch b(n);
    std::mt19937_64 rng(42);
    std::uniform_real_distribution<double> spot(80, 120), strike(70, 130), maturity(0.02, 3.0);
    for (std::size_t i = 0; i < n; ++i) {
        b.S[i] = spot(rng); b.K[i] = strike(rng); b.T[i] = maturity(rng);
        b.is_call[i] = static_cast<std::int8_t>(rng() & 1);
    }

    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif
#if defined(__VERSION__)
    std::printf("compiler      : %s\n", __VERSION__);
#endif
    std::printf("back end      : %s\nprecision     : double\ncontracts     : %zu, random S, K, T\nrepetitions   : %d\n\n", simd::kIsaName, n, reps);
    std::printf("European closed form, including curve and surface interpolation\n");
    std::printf("  %-34s %8s %14s %14s\n", "", "threads", "median M/s", "best M/s");
    const auto report = [&](const char* name, int used, auto&& work) {
        const auto [median, best] = seconds(work, reps);
        std::printf("  %-34s %8d %14.1f %14.1f\n", name, used, n / median / 1e6, n / best / 1e6);
    };
    const auto run = [&](const EuropeanOutputs& out, bool parallel) {
        return [&, out, parallel] { AnalyticalPricer::price_batch(b.inputs(), rates, dividends, surface, out, parallel); };
    };
    report("scalar libm loop, price only", 1, [&] { scalar_loop(b, rates, dividends, surface); });
    report("SIMD, price only", 1, run(b.price_only(), false));
    report("SIMD, price + 5 Greeks", 1, run(b.with_greeks(), false));
    if (threads > 1) {
        report("SIMD, price only", threads, run(b.price_only(), true));
        report("SIMD, price + 5 Greeks", threads, run(b.with_greeks(), true));
    }

    double sink = 0;
    const int m = 20000;
    const auto aad = seconds([&] { for (int i = 0; i < m; ++i) sink += aad_greeks(b.S[i % n], 100, 1, .03, .01, .2, OptionType::Call).gamma; }, reps);
    const auto bucketed = seconds([&] { for (int i = 0; i < m; ++i) sink += aad_market_risk(b.S[i % n], 100, .7, OptionType::Call, rates, dividends, surface).delta; }, reps);
    std::printf("\nAAD, one contract, one thread\n  %-34s %14.2f us median\n  %-34s %14.2f us median\n",
                "9 Greeks (forward over reverse)", 1e6 * aad.first / m, "delta + 45 market buckets", 1e6 * bucketed.first / m);

    std::printf("\nAmerican put (S=K=100, T=1, r=5%%, vol=20%%), Crank-Nicolson + PSOR, one thread\n");
    for (const int steps : {50, 100, 200}) {
        PdeSettings s; s.space_steps = 2 * steps; s.time_steps = steps;
        AmericanResult a{};
        const auto t = seconds([&] { a = AmericanPDESolver::solve(100, 100, 1, .05, 0, .2, OptionType::Put, s); }, reps);
        std::printf("  %3d x %-3d grid   price %.5f   %8.2f ms   %.1f sweeps/step\n", 2 * steps, steps, a.price, 1e3 * t.first, a.average_iterations);
    }
    return sink == 12345.0;  // keeps the AAD loops from being optimised away
}

// Self-contained tests: no framework to install. Each check compares against something
// computed independently of the code under test.
#include "aad_pricer.hpp"
#include "analytical_pricer.hpp"
#include "calibration.hpp"
#include "pde_solver.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <new>
#include <random>
#include <string>
#include <vector>

using namespace quant;

// Count heap allocations so that "no copies, no allocations" is a test, not a comment.
static std::atomic<long> g_allocations{0};
#if defined(__GNUC__)
#define QUANT_NOINLINE __attribute__((noinline))  // else GCC sees free() paired with new and warns
#else
#define QUANT_NOINLINE
#endif
QUANT_NOINLINE void* operator new(std::size_t n) {
    ++g_allocations;
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
QUANT_NOINLINE void operator delete(void* p) noexcept { std::free(p); }
QUANT_NOINLINE void operator delete(void* p, std::size_t) noexcept { std::free(p); }

static int g_checks = 0, g_failures = 0;

static void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) { ++g_failures; std::printf("  FAIL %s\n", what.c_str()); }
}
static void near(double got, double want, double tol, const std::string& what) {
    ++g_checks;
    if (!(std::fabs(got - want) <= tol)) {
        ++g_failures;
        std::printf("  FAIL %s: got %.15g, want %.15g, tolerance %.1e\n", what.c_str(), got, want, tol);
    }
}
template <class F>
static void throws(F f, const std::string& what) {
    bool threw = false;
    try { f(); } catch (const std::exception&) { threw = true; }
    check(threw, what + " should throw");
}

static const YieldCurve kRates({0.25, 1.0, 2.0, 5.0}, {0.030, 0.035, 0.040, 0.042});
static const YieldCurve kDividends({0.5, 3.0}, {0.010, 0.020});
static const VolatilitySurface kSurface({0.25, 1.0, 3.0}, {70, 90, 100, 110, 140},
                                        {{0.34, 0.25, 0.21, 0.20, 0.23},
                                         {0.30, 0.24, 0.21, 0.20, 0.21},
                                         {0.27, 0.23, 0.21, 0.205, 0.205}});

static double apply(simd::Vec (*f)(simd::Vec), double x) {
    double lanes[simd::kWidth];
    simd::store(lanes, f(simd::set1(x)));
    return lanes[simd::kWidth - 1];
}

static void test_vector_math() {
    double exp_err = 0, log_err = 0, cdf_abs = 0, cdf_rel = 0;
    for (int i = 0; i <= 200000; ++i) {
        const double u = i / 200000.0;
        const double x = -700 + 1400 * u;
        exp_err = std::max(exp_err, std::fabs(apply(math::exp, x) / std::exp(x) - 1));
        const double y = std::exp(-50 + 100 * u);
        const double l = std::log(y);
        if (l != 0) log_err = std::max(log_err, std::fabs(apply(math::log, y) / l - 1));
        const double z = -30 + 60 * u;
        const double c = apply(math::norm_cdf, z);
        cdf_abs = std::max(cdf_abs, std::fabs(c - math::norm_cdf(z)));
        if (z > -4) cdf_rel = std::max(cdf_rel, std::fabs(c / math::norm_cdf(z) - 1));
    }
    std::printf("  max error: exp %.1e rel, log %.1e rel, N(x) %.1e abs, %.1e rel for x > -4\n",
                exp_err, log_err, cdf_abs, cdf_rel);
    check(exp_err < 1e-15, "vector exp accuracy");
    check(log_err < 1e-15, "vector log accuracy");
    check(cdf_abs < 1e-14, "vector N(x) absolute accuracy");
    check(cdf_rel < 1e-12, "vector N(x) relative accuracy");
    check(apply(math::exp, -1e5) == 0.0, "exp underflows to zero");
}

static SoA_EuropeanBatch random_batch(std::size_t n, unsigned seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> spot(60, 150), strike(60, 150), maturity(0.02, 6.0);
    SoA_EuropeanBatch b(n);
    for (std::size_t i = 0; i < n; ++i) {
        b.S[i] = spot(rng);
        b.K[i] = strike(rng);
        b.T[i] = maturity(rng);
        b.is_call[i] = static_cast<std::int8_t>(rng() & 1);
    }
    return b;
}

static void test_batch_pricer() {
    // Textbook value: S = K = 100, r = 5%, sigma = 20%, T = 1.
    SoA_EuropeanBatch one(1);
    one.S[0] = one.K[0] = 100; one.T[0] = 1; one.is_call[0] = 1;
    AnalyticalPricer::price_batch(one.inputs(), YieldCurve::flat(0.05), YieldCurve::flat(0),
                                  VolatilitySurface::flat(0.2), one.with_greeks());
    near(one.price[0], 10.450583572185565, 1e-12, "textbook call");
    near(one.gamma[0], 0.018762017345846895, 1e-15, "textbook gamma");

    // Every output against AAD, which shares no derivative formula with the kernel.
    SoA_EuropeanBatch b = random_batch(5003, 1);  // not a multiple of any SIMD width
    AnalyticalPricer::price_batch(b.inputs(), kRates, kDividends, kSurface, b.with_greeks());
    double worst[6] = {};
    for (std::size_t i = 0; i < b.size(); ++i) {
        const double T = b.T[i];
        const AadGreeks g = aad_greeks(b.S[i], b.K[i], T, kRates.get_rate(T), kDividends.get_rate(T),
                                       kSurface.get_volatility(T, b.K[i]),
                                       b.is_call[i] ? OptionType::Call : OptionType::Put);
        const double diff[6] = {b.price[i] - g.price, b.delta[i] - g.delta, b.gamma[i] - g.gamma,
                                b.vega[i] - g.vega, b.theta[i] - g.theta, b.rho[i] - g.rho};
        for (int j = 0; j < 6; ++j) worst[j] = std::max(worst[j], std::fabs(diff[j]));
    }
    std::printf("  SIMD vs AAD, max abs diff: price %.1e delta %.1e gamma %.1e vega %.1e theta %.1e rho %.1e\n",
                worst[0], worst[1], worst[2], worst[3], worst[4], worst[5]);
    for (double w : worst) check(w < 2e-11, "SIMD kernel agrees with AAD");

    // Same contract, same answer, wherever it sits; and price-only equals the Greeks path.
    SoA_EuropeanBatch prices = random_batch(5003, 1);
    AnalyticalPricer::price_batch(prices.inputs(), kRates, kDividends, kSurface, prices.price_only(), true);
    bool same = true;
    for (std::size_t i = 0; i < b.size(); ++i) same = same && prices.price[i] == b.price[i];
    check(same, "parallel price-only path is bitwise equal to the serial Greeks path");
    for (std::size_t n = 1; n <= 9; ++n) {
        SoA_EuropeanBatch s = random_batch(n, 1);
        AnalyticalPricer::price_batch(s.inputs(), kRates, kDividends, kSurface, s.price_only());
        check(s.price[n - 1] == b.price[n - 1], "tail handling, batch of " + std::to_string(n));
    }

    const MarketSnapshot snapshot(kRates, kDividends, kSurface);
    const long before = g_allocations;
    AnalyticalPricer::price_batch(b.inputs(), snapshot, b.with_greeks());
    const long after = g_allocations;  // read before check() builds its message string
    check(after == before, "price_batch performs no heap allocation");
}

static void test_edge_cases() {
    SoA_EuropeanBatch b(6);
    const double S[] = {110, 90, 100, -1, NAN, 100}, K[] = {100, 100, 100, 100, 100, 100};
    const double T[] = {0, 0, 0, 1, 1, -0.5};
    for (std::size_t i = 0; i < 6; ++i) { b.S[i] = S[i]; b.K[i] = K[i]; b.T[i] = T[i]; b.is_call[i] = 1; }
    AnalyticalPricer::price_batch(b.inputs(), kRates, kDividends, kSurface, b.with_greeks());
    near(b.price[0], 10, 1e-9, "expiring ITM call is intrinsic");
    near(b.price[1], 0, 1e-9, "expiring OTM call is zero");
    near(b.price[2], 0, 1e-4, "expiring ATM call is about zero");
    near(b.delta[0], 1, 1e-9, "expiring ITM delta");
    for (int i = 3; i < 6; ++i) check(std::isnan(b.price[i]) && std::isnan(b.rho[i]), "invalid input gives NaN");
}

static void test_market_data() {
    near(kRates.get_rate(1.5), 0.0375, 1e-16, "rate interpolates");
    near(kRates.get_rate(0.01), 0.030, 0, "rate extrapolates flat, left");
    near(kRates.get_rate(9), 0.042, 1e-17, "rate extrapolates flat, right");
    for (std::size_t i = 0; i < 4; ++i) near(kRates.get_rate(kRates.tenors()[i]), kRates.zero_rates()[i], 1e-17, "curve hits its node");
    near(kRates.get_discount_factor(0.7) * std::exp(-kRates.get_forward_rate(0.7, 3.1) * 2.4),
         kRates.get_discount_factor(3.1), 1e-15, "forward rate is consistent with discount factors");
    near(kSurface.get_volatility(0.625, 95), (0.25 + 0.21 + 0.24 + 0.21) / 4, 1e-15, "bilinear midpoint");
    near(kSurface.get_volatility(1.0, 110), 0.20, 1e-16, "surface hits its node");
    near(kSurface.get_volatility(50, 1000), 0.205, 1e-16, "surface extrapolates flat");
    near(VolatilitySurface({1.0}, {100.0}, {{0.2}}).get_volatility(3, 50), 0.2, 0, "1x1 surface");

    // The flattened snapshot must agree with the curve and surface objects everywhere: at the
    // nodes, just either side of them, outside the grid, and for widely uneven node spacing.
    const YieldCurve uneven({1e-5, 0.5, 30}, {0.01, 0.02, 0.05});  // forces the binary-search path
    for (const YieldCurve* curve : {&kRates, &uneven}) {
        const MarketSnapshot m(*curve, kDividends, kSurface);
        std::vector<double> Ts{0, 1e-9, 0.4, 0.77, 1.9, 2.5, 4, 50}, Ks{1, 71, 95, 104.5, 139, 1e4};
        for (const auto* nodes : {&curve->tenors(), &kDividends.tenors(), &kSurface.tenors()})
            for (double t : *nodes) for (double e : {-1e-12, 0.0, 1e-12}) Ts.push_back(t + e);
        for (double k : kSurface.strikes()) for (double e : {-1e-9, 0.0, 1e-9}) Ks.push_back(k + e);
        double worst = 0;
        for (double t : Ts) for (double k : Ks) {
            double r, q, v;
            m.lookup(t, k, r, q, v);
            worst = std::max({worst, std::fabs(r - curve->get_rate(t)), std::fabs(q - kDividends.get_rate(t)),
                              std::fabs(v - kSurface.get_volatility(t, k))});
        }
        near(worst, 0, 1e-14, "snapshot agrees with curves and surface");
    }
    throws([] { YieldCurve({2, 1}, {0.1, 0.1}); }, "unsorted tenors");
    throws([] { YieldCurve({}, {}); }, "empty curve");
    throws([] { VolatilitySurface({1, 2}, {90, 100}, {{0.2, 0.2}, {0.2}}); }, "ragged surface");
    throws([] { VolatilitySurface({1}, {100}, {{-0.2}}); }, "negative vol");

    const YieldCurve zero = YieldCurve::flat(0);
    check(VolatilitySurface({0.5, 1}, {80, 100, 120}, {{.2, .2, .2}, {.2, .2, .2}}).check_arbitrage(100, zero, zero).clean(),
          "flat surface is arbitrage-free");
    check(VolatilitySurface({0.5, 1}, {80, 100, 120}, {{.4, .4, .4}, {.2, .2, .2}}).check_arbitrage(100, zero, zero).calendar_violations == 3,
          "falling total variance is flagged");
    // Individually sensible vols, but the slope drops at K = 100, so the density is negative there.
    check(VolatilitySurface({1}, {80, 100, 120}, {{.18, .22, .18}}).check_arbitrage(100, zero, zero).butterfly_violations == 1,
          "concave kink is flagged");
}

static void test_aad() {
    // Products, quotients and every elementary function, against central differences.
    using R = aad::Var<double>;
    const auto f = [](auto x, auto y) {
        using std::exp; using std::log; using std::sqrt; using math::norm_cdf;
        return exp(x * y) / sqrt(x + y) - log(x) * norm_cdf(y - x) + x * x * x;
    };
    aad::Tape<double>::active().clear();
    const R x = R::input(0.7), y = R::input(1.3);
    const R z = f(x, y);
    aad::Tape<double>::active().propagate(z.index());
    const double h = 1e-5;
    near(x.adjoint(), (f(0.7 + h, 1.3) - f(0.7 - h, 1.3)) / (2 * h), 1e-8, "AAD d/dx");
    near(y.adjoint(), (f(0.7, 1.3 + h) - f(0.7, 1.3 - h)) / (2 * h), 1e-8, "AAD d/dy");
    aad::Tape<double>::active().propagate(z.index());
    near(x.adjoint(), (f(0.7 + h, 1.3) - f(0.7 - h, 1.3)) / (2 * h), 1e-8, "a second sweep does not accumulate");

    // Textbook closed forms for the Greeks the batch kernel does not report.
    const double S = 105, K = 100, T = 0.8, r = 0.04, q = 0.015, v = 0.25;
    const AadGreeks g = aad_greeks(S, K, T, r, q, v, OptionType::Call);
    const double sd = v * std::sqrt(T), d1 = (std::log(S / K) + (r - q) * T) / sd + sd / 2, d2 = d1 - sd;
    near(g.vanna, -std::exp(-q * T) * math::norm_pdf(d1) * d2 / v, 1e-13, "vanna");
    near(g.dual_delta, -std::exp(-r * T) * math::norm_cdf(d2), 1e-14, "dual delta");
    near(g.dividend_rho, -T * S * std::exp(-q * T) * math::norm_cdf(d1), 1e-11, "dividend rho");
    near(g.charm, q * std::exp(-q * T) * math::norm_cdf(d1) -
         std::exp(-q * T) * math::norm_pdf(d1) * (2 * (r - q) * T - d2 * sd) / (2 * T * sd), 1e-13, "charm");
    // Black-Scholes PDE: theta + (r-q) S delta + 1/2 sigma^2 S^2 gamma = r V
    near(g.theta + (r - q) * S * g.delta + 0.5 * v * v * S * S * g.gamma, r * g.price, 1e-12, "PDE identity");
    throws([] { aad_greeks(100, 100, 0, 0, 0, 0.2, OptionType::Call); }, "AAD at expiry");

    // Bucketed risk against bumping each quote and repricing.
    const double Tm = 1.4, Km = 97;
    const MarketRisk m = aad_market_risk(S, Km, Tm, OptionType::Put, kRates, kDividends, kSurface);
    const auto price = [&](const YieldCurve& c, const VolatilitySurface& s) {
        return black_scholes(S, Km, Tm, c.get_rate(Tm), kDividends.get_rate(Tm), s.get_volatility(Tm, Km), OptionType::Put);
    };
    for (std::size_t i = 0; i < 4; ++i) {
        auto up = kRates.zero_rates(), dn = up;
        up[i] += h; dn[i] -= h;
        near(m.discount_nodes[i], (price(YieldCurve(kRates.tenors(), up), kSurface) - price(YieldCurve(kRates.tenors(), dn), kSurface)) / (2 * h), 1e-6, "rate bucket");
    }
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 5; ++j) {
            std::vector<std::vector<double>> up(3, std::vector<double>(5));
            for (std::size_t a = 0; a < 15; ++a) up[a / 5][a % 5] = kSurface.vols()[a];
            auto dn = up;
            up[i][j] += h; dn[i][j] -= h;
            near(m.vol_nodes[i * 5 + j], (price(kRates, VolatilitySurface(kSurface.tenors(), kSurface.strikes(), up)) -
                 price(kRates, VolatilitySurface(kSurface.tenors(), kSurface.strikes(), dn))) / (2 * h), 1e-6, "vol bucket");
        }
}

// Independent reference: Cox-Ross-Rubinstein tree, averaging n and n+1 steps to cancel the
// odd-even oscillation.
static double crr(double S, double K, double T, double r, double q, double v, OptionType type) {
    const double w = type == OptionType::Call ? 1 : -1;
    const auto tree = [&](int n) {
        const double dt = T / n, u = std::exp(v * std::sqrt(dt)), d = 1 / u;
        const double p = (std::exp((r - q) * dt) - d) / (u - d), df = std::exp(-r * dt);
        std::vector<double> V(n + 1), X(2 * n + 1);
        for (int j = 0; j <= 2 * n; ++j) X[j] = S * std::exp(v * std::sqrt(dt) * (j - n));
        for (int j = 0; j <= n; ++j) V[j] = std::max(0.0, w * (X[2 * j] - K));
        for (int m = n - 1; m >= 0; --m)
            for (int j = 0; j <= m; ++j)
                V[j] = std::max(df * (p * V[j + 1] + (1 - p) * V[j]), w * (X[2 * j + n - m] - K));
        return V[0];
    };
    return 0.5 * (tree(4000) + tree(4001));
}

static void test_american() {
    struct Case { double S, K, T, r, q, v; OptionType type; };
    const Case cases[] = {
        {36, 40, 1, 0.06, 0, 0.2, OptionType::Put},
        {100, 100, 1, 0.05, 0, 0.2, OptionType::Put},
        {110, 100, 0.25, 0.08, 0, 0.35, OptionType::Put},
        {100, 100, 2, 0.03, 0.07, 0.25, OptionType::Call},
        {90, 100, 0.5, 0.02, 0.05, 0.15, OptionType::Call},
        {100, 100, 1, 0.10, 0, 0.05, OptionType::Put},  // exercise boundary only 1% below strike
        {25, 100, 1, 0.05, 0, 0.3, OptionType::Put},    // spot far below strike
    };
    double worst = 0;
    for (const Case& c : cases) {
        const AmericanResult a = AmericanPDESolver::solve(c.S, c.K, c.T, c.r, c.q, c.v, c.type);
        const double reference = crr(c.S, c.K, c.T, c.r, c.q, c.v, c.type);
        worst = std::max(worst, std::fabs(a.price - reference));
        std::printf("  S=%-3g K=%-3g T=%-4g vol=%-4g %s  pde %.5f  tree %.5f  premium %.5f  sweeps/step %.0f\n",
                    c.S, c.K, c.T, c.v, c.type == OptionType::Call ? "call" : "put ", a.price, reference,
                    a.early_exercise_premium, a.average_iterations);
        near(a.price, reference, 1e-3, "American price vs binomial tree");
        check(a.price >= std::max(0.0, (c.type == OptionType::Call ? 1 : -1) * (c.S - c.K)), "never below intrinsic");
    }
    std::printf("  worst difference from tree %.1e\n", worst);

    // The American leg is iterative and the European leg direct, so converge PSOR tightly here.
    PdeSettings tight;
    tight.tolerance = 1e-13;
    const AmericanResult no_div = AmericanPDESolver::solve(100, 95, 1, 0.05, 0, 0.2, OptionType::Call, tight);
    near(no_div.early_exercise_premium, 0, 1e-8, "no early exercise of a call without dividends");
    check(std::isnan(no_div.exercise_boundary), "and so no exercise boundary");

    // McDonald-Schroder symmetry: C(S, K, r, q) = P(K, S, q, r).
    near(AmericanPDESolver::solve(100, 90, 1, 0.03, 0.06, 0.3, OptionType::Call).price,
         AmericanPDESolver::solve(90, 100, 1, 0.06, 0.03, 0.3, OptionType::Put).price, 1e-3, "put-call symmetry");

    // Curves: the European grid must reproduce the closed form, which only sees r(T), q(T).
    const AmericanResult curve = AmericanPDESolver::solve(100, 100, 2, OptionType::Put, kRates, kDividends, kSurface);
    near(curve.european_grid, curve.european_closed_form, 3e-3, "European grid with curves");
    check(curve.early_exercise_premium > 0, "premium with curves");

    // Delta and gamma against bumping the solver.
    const auto put = [](double S) { return AmericanPDESolver::solve(S, 100, 1, 0.05, 0, 0.2, OptionType::Put); };
    near(put(105).delta, (put(106).price - put(104).price) / 2, 1e-3, "American delta");
    near(put(105).gamma, (put(108).price - 2 * put(105).price + put(102).price) / 9, 1e-3, "American gamma");
    // Extreme inputs, including drift-dominated ones where central differences alone make PSOR
    // diverge (found when inverting real quotes at trial volatilities near zero).
    int solved = 0, attempted = 0;
    for (double v : {0.001, 0.01, 0.1, 1.0, 5.0})
        for (double T : {0.01, 0.25, 5.0})
            for (double r : {-0.02, 0.0, 0.15})
                for (double q : {-0.05, 0.0, 0.2})
                    for (OptionType type : {OptionType::Put, OptionType::Call}) {
                        ++attempted;
                        try {
                            const AmericanResult a = AmericanPDESolver::solve(99, 100, T, r, q, v, type);
                            const double cap = type == OptionType::Call ? 99 * std::exp(std::max(0., -q) * T) : 100 * std::exp(std::max(0., -r) * T);
                            solved += a.price >= std::max(0., type == OptionType::Call ? -1. : 1.) && a.price <= cap + 1e-6;
                        } catch (const std::exception&) {}
                    }
    check(solved == attempted, "extreme inputs solve within no-arbitrage bounds: " + std::to_string(solved) + " of " + std::to_string(attempted));
    throws([] { AmericanPDESolver::solve(100, 100, 0, 0.05, 0, 0.2, OptionType::Put); }, "T = 0");
    PdeSettings starved; starved.max_iterations = 1;
    throws([&] { AmericanPDESolver::solve(100, 100, 1, 0.05, 0, 0.2, OptionType::Put, starved); }, "PSOR that cannot converge");
}

static void test_calibration() {
    // Treasury par yields, 20 November 2026.
    const std::vector<double> T{1 / 12., 1.5 / 12, 2 / 12., 0.25, 4 / 12., 0.5, 1, 2, 3, 5, 7, 10, 20, 30};
    const std::vector<double> y{.0419, .0426, .0428, .0432, .0432, .0438, .0451, .0463, .0465, .0471, .0480, .0492, .0534, .0531};
    const YieldCurve curve = bootstrap_par_curve(T, y);
    double worst = 0;
    for (std::size_t i = 0; i < T.size(); ++i)
        worst = std::max(worst, std::fabs(T[i] <= 0.5 ? curve.get_discount_factor(T[i]) * (1 + y[i] * T[i]) - 1
                                                      : coupon_bond_price(curve, T[i], y[i]) - 1));
    near(worst, 0, 1e-12, "bootstrapped curve reprices every par yield");
    // A flat 5% semiannual par curve has a flat continuous zero rate of 2 ln(1.025).
    near(bootstrap_par_curve({1, 2, 5, 10}, {.05, .05, .05, .05}).get_rate(7), 2 * std::log(1.025), 1e-13, "flat par curve");
    throws([] { bootstrap_par_curve({1.3}, {.05}); }, "par maturity off the coupon grid");

    double european = 0, american = 0;
    for (double K : {60., 90., 100., 115., 160.})
        for (double t : {0.02, 0.5, 3.0})
            for (double v : {0.08, 0.3, 1.2})
                for (OptionType type : {OptionType::Call, OptionType::Put}) {
                    const double p = black_scholes(100., K, t, .04, .015, v, type);
                    const double vega = detail::black_scholes_vega(100, K, t, .04, .015, v);
                    if (vega < 0.05) continue;  // the price does not identify the volatility
                    european = std::max(european, std::fabs(implied_volatility(p, 100, K, t, .04, .015, type) - v));
                    const double a = AmericanPDESolver::solve(100, K, t, .04, .015, v, type).price;
                    if (a - std::max(0., (type == OptionType::Call ? 1 : -1) * (100 - K)) < 0.01) continue;
                    american = std::max(american, std::fabs(american_implied_volatility(a, 100, K, t, .04, .015, type) - v));
                }
    std::printf("  implied vol round trip, max error: European %.1e, American %.1e\n", european, american);
    near(european, 0, 1e-9, "European implied vol round trip");
    near(american, 0, 1e-5, "American implied vol round trip");
    check(std::isnan(implied_volatility(101, 100, 100, 1, 0, 0, OptionType::Call)), "price above spot has no implied vol");
    check(std::isnan(american_implied_volatility(20, 80, 100, 1, .05, 0, OptionType::Put)), "price at intrinsic has no implied vol");
}

int main() {
    const std::pair<const char*, void (*)()> tests[] = {
        {"vector math", test_vector_math}, {"batch pricer", test_batch_pricer},
        {"edge cases", test_edge_cases},   {"market data", test_market_data},
        {"AAD", test_aad},                 {"American PDE", test_american},
        {"calibration", test_calibration}};
    std::printf("Back end: %s\n", simd::kIsaName);
    for (const auto& [name, run] : tests) { std::printf("[%s]\n", name); run(); }
    std::printf("%d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}

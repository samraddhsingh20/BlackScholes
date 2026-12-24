#ifndef QUANT_ENGINE_ANALYTICAL_PRICER_HPP
#define QUANT_ENGINE_ANALYTICAL_PRICER_HPP

#include "contracts.hpp"
#include "market_snapshot.hpp"
#include "math_utils.hpp"
#include "simd.hpp"

#include <algorithm>
#include <cstddef>
#include <limits>

namespace quant {

/**
 * Batch Black-Scholes-Merton pricer: closed form, double precision, explicit SIMD.
 *
 * Work proceeds in blocks of 512 contracts. For each block the market lookups fill three
 * small stack arrays (r, q, sigma); then the vector kernel runs over the block. Everything a
 * block touches fits in L1, pricing allocates nothing, and blocks are independent, so OpenMP
 * can hand them to threads without locks. Threads take 8 blocks at a time on demand, because
 * laptop chips mix fast and slow cores and an even split would wait for the slow ones.
 *
 * Greeks: vega and rho are per unit (not per 1%), theta is per year. Rho and theta treat
 * the interpolated zero rate as a flat rate. Delta holds sigma(T, K) fixed as spot moves
 * ("sticky strike"), because the surface does not depend on spot.
 *
 * A contract with S <= 0, K <= 0, T < 0 or a NaN returns NaN in every output.
 */
class AnalyticalPricer {
public:
    static constexpr std::size_t kBlock = 512;

    static void price_batch(const EuropeanInputs& in, const MarketSnapshot& market,
                            const EuropeanOutputs& out, bool parallel = false) noexcept {
        const auto blocks = static_cast<std::ptrdiff_t>((in.size + kBlock - 1) / kBlock);
        (void)parallel;  // unused when compiled without OpenMP
#pragma omp parallel for schedule(dynamic, 8) if (parallel)
        for (std::ptrdiff_t b = 0; b < blocks; ++b) {
            const std::size_t begin = static_cast<std::size_t>(b) * kBlock;
            const std::size_t count = std::min(kBlock, in.size - begin);
            alignas(kCacheLine) double r[kBlock], q[kBlock], sigma[kBlock], sign[kBlock];
            for (std::size_t i = 0; i < count; ++i)
                market.lookup(in.T[begin + i], in.K[begin + i], r[i], q[i], sigma[i]);
            for (std::size_t i = 0; i < count; ++i) sign[i] = in.is_call[begin + i] ? 1.0 : -1.0;
            const Columns c{in.S + begin, in.K + begin, in.T + begin, r, q, sigma, sign};
            if (out.delta) {
                run<true>(c, count, {out.price + begin, out.delta + begin, out.gamma + begin,
                                     out.vega + begin, out.theta + begin, out.rho + begin});
            } else {
                run<false>(c, count, {out.price + begin});
            }
        }
    }

    // Convenience form. Building the snapshot takes microseconds and allocates; build it once
    // and use the form above when pricing many small batches against the same market.
    static void price_batch(const EuropeanInputs& in, const YieldCurve& discount_curve,
                            const YieldCurve& dividend_curve, const VolatilitySurface& vol_surface,
                            const EuropeanOutputs& out, bool parallel = false) {
        price_batch(in, MarketSnapshot(discount_curve, dividend_curve, vol_surface), out, parallel);
    }

private:
    struct Columns { const double *S, *K, *T, *r, *q, *sigma, *sign; };

    template <bool Greeks>
    static void run(const Columns& c, std::size_t n, const EuropeanOutputs& out) noexcept {
        constexpr std::size_t W = simd::kWidth;
        std::size_t i = 0;
        for (; i + W <= n; i += W) step<Greeks>(c, i, out, i);
        if (i == n) return;

        // Tail: pad the last few contracts to a full register and use the same kernel, so a
        // contract's result never depends on its position in the batch.
        double pad[7][W], res[6][W];
        const double* src[7] = {c.S, c.K, c.T, c.r, c.q, c.sigma, c.sign};
        for (std::size_t col = 0; col < 7; ++col)
            for (std::size_t j = 0; j < W; ++j) pad[col][j] = src[col][std::min(i + j, n - 1)];
        const Columns p{pad[0], pad[1], pad[2], pad[3], pad[4], pad[5], pad[6]};
        step<Greeks>(p, 0, {res[0], res[1], res[2], res[3], res[4], res[5]}, 0);
        for (std::size_t j = 0; i + j < n; ++j) {
            out.price[i + j] = res[0][j];
            if constexpr (Greeks) {
                out.delta[i + j] = res[1][j];
                out.gamma[i + j] = res[2][j];
                out.vega[i + j] = res[3][j];
                out.theta[i + j] = res[4][j];
                out.rho[i + j] = res[5][j];
            }
        }
    }

    // Prices kWidth contracts. With w = +1 for a call and -1 for a put, one formula covers both:
    //   price = w * ( S e^{-qT} N(w d1) - K e^{-rT} N(w d2) )
    //
    // Two identities keep the slow operations down to three exponentials, three divisions
    // (four with Greeks) and one square root:
    //   - S e^{-qT} n(d1) = K e^{-rT} n(d2), so one Gaussian G serves both normal CDFs;
    //   - G/(ab) gives G/a = b * G/(ab) and G/b = a * G/(ab), so two quotients share a division.
    template <bool Greeks>
    static inline void step(const Columns& c, std::size_t i, const EuropeanOutputs& out,
                            std::size_t o) noexcept {
        using namespace simd;
        const Vec S = load(c.S + i), K = load(c.K + i), T_in = load(c.T + i);
        const Vec r = load(c.r + i), q = load(c.q + i), w = load(c.sign + i);
        const Vec sigma = load(c.sigma + i);
        const Vec zero = set1(0.0), one = set1(1.0), half = set1(0.5);

        // Floor T at 1e-12 years (about 30 microseconds) so an expiring option returns its
        // discounted intrinsic value rather than 0/0.
        const Vec T = max(T_in, set1(1e-12));
        const Vec sqrt_T = sqrt(T);
        const Vec sd = sigma * sqrt_T;
        const Vec inv_sd = one / sd;
        const Vec rT = r * T, qT = q * T;
        const Vec d1 = fmadd(math::log_ratio(S, K) + (rT - qT), inv_sd, half * sd);
        const Vec d2 = d1 - sd;

        const Vec gauss = math::exp(-(half * d1 * d1));
        const Vec df_q = math::exp(-qT);
        const Vec S_df = S * df_q;
        const Vec K_df = K * math::exp(-rT);
        const Vec G = S_df * gauss;

        // tail1 = S e^{-qT} N(-|d1|) and tail2 = K e^{-rT} N(-|d2|), from a shared division.
        const math::TailRatio t1 = math::norm_tail(abs(d1)), t2 = math::norm_tail(abs(d2));
        const Vec qq = t1.q * t2.q;
        const Vec G_inv_qq = G / qq;
        const Vec tail1 = G_inv_qq * (t1.p * t2.q);
        const Vec tail2 = G_inv_qq * (t2.p * t1.q);
        const Vec S_leg = select(w * d1 > zero, S_df - tail1, tail1);  // S e^{-qT} N(w d1)
        const Vec K_leg = select(w * d2 > zero, K_df - tail2, tail2);  // K e^{-rT} N(w d2)

        // Comparisons with NaN are false, so NaN inputs also land in the invalid branch.
        const Vec inf = set1(std::numeric_limits<double>::infinity());
        const Mask valid = (S > zero) & (K > zero) & (T_in > set1(-1e-300)) &
                           (S < inf) & (K < inf) & (T_in < inf);
        const Vec nan = set1(std::numeric_limits<double>::quiet_NaN());

        store(out.price + o, select(valid, w * (S_leg - K_leg), nan));
        if constexpr (Greeks) {
            const Vec inv_S = one / S;
            const Vec S_pdf = set1(math::ONE_OVER_SQRT_2PI) * G;                  // S e^{-qT} n(d1)
            const Vec decay = S_pdf * sigma * half * (sigma * inv_sd);            // 1/sqrt(T) = sigma/sd
            const Vec carry = w * (r * K_leg - q * S_leg);
            store(out.delta + o, select(valid, w * S_leg * inv_S, nan));
            store(out.gamma + o, select(valid, S_pdf * inv_sd * inv_S * inv_S, nan));
            store(out.vega + o, select(valid, S_pdf * sqrt_T, nan));
            store(out.theta + o, select(valid, -(decay + carry), nan));
            store(out.rho + o, select(valid, w * T * K_leg, nan));
        }
    }
};

}  // namespace quant

#endif  // QUANT_ENGINE_ANALYTICAL_PRICER_HPP

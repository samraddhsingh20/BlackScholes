#ifndef QUANT_ENGINE_ANALYTICAL_PRICER_HPP
#define QUANT_ENGINE_ANALYTICAL_PRICER_HPP

#include "contracts.hpp"
#include "math_utils.hpp"
#include "yield_curve.hpp"
#include "volatility_surface.hpp"
#include <cmath>

namespace quant {

class AnalyticalPricer {
public:
    static void price_batch(
        SoA_EuropeanBatch& batch, 
        const YieldCurve& discount_curve,
        const YieldCurve& dividend_curve,
        const VolatilitySurface& vol_surface) noexcept // <--- Added Vol Surface
    {
        const std::size_t n = batch.size;

        // STEP 1: Term Structure & Volatility Extraction (Non-SIMD)
        for (std::size_t i = 0; i < n; ++i) {
            batch.r[i]     = discount_curve.get_rate(batch.T[i]);
            batch.q[i]     = dividend_curve.get_rate(batch.T[i]);
            batch.sigma[i] = vol_surface.get_volatility(batch.T[i], batch.K[i]); // <--- 2D Interpolation
        }
        
        // __restrict keyword hints to compiler that arrays do not overlap
        const double* __restrict S = batch.S.data();
        const double* __restrict K = batch.K.data();
        const double* __restrict T = batch.T.data();
        const double* __restrict r = batch.r.data();
        const double* __restrict q = batch.q.data();
        const double* __restrict sig = batch.sigma.data();
        const int8_t* __restrict is_call = batch.is_call.data();

        double* __restrict price = batch.price.data();
        double* __restrict delta = batch.delta.data();
        double* __restrict gamma = batch.gamma.data();
        double* __restrict vega  = batch.vega.data();
        double* __restrict theta = batch.theta.data();
        double* __restrict rho   = batch.rho.data();

        // STEP 2: SIMD Vectorized Math Loop (Remains unchanged, operating at maximum speed)
        #pragma omp simd
        for (std::size_t i = 0; i < n; ++i) {
            const double sqrt_T = std::sqrt(T[i]);
            const double df_r   = std::exp(-r[i] * T[i]);
            const double df_q   = std::exp(-q[i] * T[i]);

            const double d1 = (std::log(S[i] / K[i]) + (r[i] - q[i] + 0.5 * sig[i] * sig[i]) * T[i]) / (sig[i] * sqrt_T);
            const double d2 = d1 - sig[i] * sqrt_T;

            const double Nd1  = math::norm_cdf(d1);
            const double Nd2  = math::norm_cdf(d2);
            const double nNd1 = math::norm_cdf(-d1);
            const double nNd2 = math::norm_cdf(-d2);
            const double pdf_d1 = math::norm_pdf(d1);

            if (is_call[i] == 1) {
                price[i] = S[i] * df_q * Nd1 - K[i] * df_r * Nd2;
                delta[i] = df_q * Nd1;
                theta[i] = -(S[i] * df_q * pdf_d1 * sig[i]) / (2.0 * sqrt_T)
                           - r[i] * K[i] * df_r * Nd2
                           + q[i] * S[i] * df_q * Nd1;
                rho[i]   = K[i] * T[i] * df_r * Nd2;
            } else {
                price[i] = K[i] * df_r * nNd2 - S[i] * df_q * nNd1;
                delta[i] = -df_q * nNd1;
                theta[i] = -(S[i] * df_q * pdf_d1 * sig[i]) / (2.0 * sqrt_T)
                           + r[i] * K[i] * df_r * nNd2
                           - q[i] * S[i] * df_q * nNd1;
                rho[i]   = -K[i] * T[i] * df_r * nNd2;
            }

            gamma[i] = (df_q * pdf_d1) / (S[i] * sig[i] * sqrt_T);
            vega[i]  = S[i] * df_q * sqrt_T * pdf_d1;
        }
    }
};

} // namespace quant

#endif // QUANT_ENGINE_ANALYTICAL_PRICER_HPP
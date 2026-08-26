#ifndef QUANT_ENGINE_MATH_UTILS_HPP
#define QUANT_ENGINE_MATH_UTILS_HPP

#include <cmath>
#include <numbers>

namespace quant::math {

inline constexpr double SQRT_2PI = 2.506628274631000502415765284811;
inline constexpr double ONE_OVER_SQRT_2PI = 0.398942280401432677939946059934;

/**
 * Standard Normal Probability Density Function (PDF)
 */
inline double norm_pdf(double x) noexcept {
    return ONE_OVER_SQRT_2PI * std::exp(-0.5 * x * x);
}

/**
 * High-precision rational approximation of Standard Normal CDF (Abramowitz & Stegun).
 * Inlined and loop-free for SIMD compiler auto-vectorization.
 */
inline double norm_cdf(double x) noexcept {
    const double k = 1.0 / (1.0 + 0.2316419 * std::abs(x));
    const double poly = k * (0.319381530 +
                        k * (-0.356563782 +
                        k * (1.781477937 +
                        k * (-1.821255978 +
                        k * 1.330274429))));
    const double approx = 1.0 - ONE_OVER_SQRT_2PI * std::exp(-0.5 * x * x) * poly;
    return (x >= 0.0) ? approx : (1.0 - approx);
}

} // namespace quant::math

#endif // QUANT_ENGINE_MATH_UTILS_HPP
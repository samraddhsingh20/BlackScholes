#ifndef QUANT_ENGINE_MATH_UTILS_HPP
#define QUANT_ENGINE_MATH_UTILS_HPP

#include "simd.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>

namespace quant::math {

inline constexpr double ONE_OVER_SQRT_2PI = 0.398942280401432677939946059934;
inline constexpr double ONE_OVER_SQRT_2 = 0.707106781186547524400844362105;

// ---------------------------------------------------------------------------
// Scalar reference versions (used by the AAD tape, the PDE control variate, tests)
// ---------------------------------------------------------------------------

inline double norm_pdf(double x) noexcept { return ONE_OVER_SQRT_2PI * std::exp(-0.5 * x * x); }

// erfc, not 1 - erf, keeps full relative accuracy in the left tail.
inline double norm_cdf(double x) noexcept { return 0.5 * std::erfc(-x * ONE_OVER_SQRT_2); }

// ---------------------------------------------------------------------------
// Vector versions
// ---------------------------------------------------------------------------

/**
 * exp(x). Write x = n*ln2 + r with |r| <= ln2/2, so exp(x) = 2^n * exp(r).
 * exp(r) is a degree-13 Taylor polynomial (truncation error below 1e-17).
 * ln2 is split into high and low parts so that r keeps its low-order bits.
 * Results below about 1e-307 flush to zero; x is clamped at 709 on the right.
 */
inline simd::Vec exp(simd::Vec x) noexcept {
    using namespace simd;
    const Vec clamped = min(max(x, set1(-708.0)), set1(709.0));
    const Vec n = round(clamped * set1(1.4426950408889634074));
    Vec r = fnmadd(n, set1(6.93147180369123816490e-01), clamped);
    r = fnmadd(n, set1(1.90821492927058770002e-10), r);

    Vec p = set1(1.0 / 6227020800.0);
    p = fmadd(p, r, set1(1.0 / 479001600.0));
    p = fmadd(p, r, set1(1.0 / 39916800.0));
    p = fmadd(p, r, set1(1.0 / 3628800.0));
    p = fmadd(p, r, set1(1.0 / 362880.0));
    p = fmadd(p, r, set1(1.0 / 40320.0));
    p = fmadd(p, r, set1(1.0 / 5040.0));
    p = fmadd(p, r, set1(1.0 / 720.0));
    p = fmadd(p, r, set1(1.0 / 120.0));
    p = fmadd(p, r, set1(1.0 / 24.0));
    p = fmadd(p, r, set1(1.0 / 6.0));
    p = fmadd(p, r, set1(0.5));
    p = fmadd(p, r, set1(1.0));
    p = fmadd(p, r, set1(1.0));

    // Adding 2^52 puts the integer n + 1023 in the low mantissa bits; shifting it
    // left by 52 moves it into the exponent field, which is the double 2^n.
    const Vec two_n = shift_left_52(n + set1(4503599627370496.0 + 1023.0));
    return select(x < set1(-708.0), set1(0.0), p * two_n);
}

/**
 * log(x) for positive, normal x. Write x = m * 2^e with m in [sqrt(1/2), sqrt(2)).
 * With s = (m-1)/(m+1), log(m) = 2*(s + s^3/3 + s^5/5 + ...), and |s| <= 0.172.
 */
inline simd::Vec log(simd::Vec x) noexcept {
    using namespace simd;
    const Vec mantissa_bits = set1(std::bit_cast<double>(std::uint64_t{0x000FFFFFFFFFFFFF}));
    const Vec two52 = set1(4503599627370496.0);

    Vec m = bit_or(bit_and(x, mantissa_bits), set1(1.0));                   // in [1, 2)
    Vec e = bit_or(shift_right_52(x), two52) - set1(4503599627370496.0 + 1023.0);
    const Mask high = m > set1(1.41421356237309504880);
    m = select(high, m * set1(0.5), m);
    e = select(high, e + set1(1.0), e);

    const Vec s = (m - set1(1.0)) / (m + set1(1.0));
    const Vec z = s * s;
    Vec p = set1(1.0 / 21.0);
    p = fmadd(p, z, set1(1.0 / 19.0));
    p = fmadd(p, z, set1(1.0 / 17.0));
    p = fmadd(p, z, set1(1.0 / 15.0));
    p = fmadd(p, z, set1(1.0 / 13.0));
    p = fmadd(p, z, set1(1.0 / 11.0));
    p = fmadd(p, z, set1(1.0 / 9.0));
    p = fmadd(p, z, set1(1.0 / 7.0));
    p = fmadd(p, z, set1(1.0 / 5.0));
    p = fmadd(p, z, set1(1.0 / 3.0));

    const Vec two_s = s + s;
    const Vec tail = fmadd(two_s * z, p, e * set1(1.90821492927058770002e-10));
    return fmadd(e, set1(6.93147180369123816490e-01), two_s + tail);
}

/**
 * Standard normal CDF, given gauss = exp(-x*x/2), which the pricer needs anyway.
 *
 * Hart's rational approximation (as published in G. West, "Better approximations to
 * cumulative normal functions", 2005): N(-|x|) = gauss * P6(|x|) / Q7(|x|).
 * The ratio of leading coefficients is 1/sqrt(2*pi), so P/Q also has the right
 * 1/(x*sqrt(2*pi)) behaviour in the far tail. The small tail is always the quantity
 * computed; the large side is 1 minus it.
 *
 * Measured against erfc: absolute error at most 2.2e-16 everywhere. Relative error is
 * below 1e-12 down to x = -4, then grows (5e-10 at -6, 8e-9 at -8) because the published
 * coefficients have 15 digits. That matters only for options worth less than 1e-5 of spot.
 */
inline simd::Vec norm_cdf(simd::Vec x, simd::Vec gauss) noexcept {
    using namespace simd;
    const Vec a = abs(x);
    Vec p = set1(3.52624965998911e-02);
    p = fmadd(p, a, set1(0.700383064443688));
    p = fmadd(p, a, set1(6.37396220353165));
    p = fmadd(p, a, set1(33.912866078383));
    p = fmadd(p, a, set1(112.079291497871));
    p = fmadd(p, a, set1(221.213596169931));
    p = fmadd(p, a, set1(220.206867912376));
    Vec q = set1(8.83883476483184e-02);
    q = fmadd(q, a, set1(1.75566716318264));
    q = fmadd(q, a, set1(16.064177579207));
    q = fmadd(q, a, set1(86.7807322029461));
    q = fmadd(q, a, set1(296.564248779674));
    q = fmadd(q, a, set1(637.333633378831));
    q = fmadd(q, a, set1(793.826512519948));
    q = fmadd(q, a, set1(440.413735824752));
    const Vec tail = gauss * p / q;
    return select(x > set1(0.0), set1(1.0) - tail, tail);
}

}  // namespace quant::math

#endif  // QUANT_ENGINE_MATH_UTILS_HPP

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
 * exp(r) is 1 + r + r^2 * p(r) with p the degree-9 minimax polynomial (Remez), whose
 * relative error is 3.6e-18. A Taylor series needs two more terms for the same accuracy.
 * ln2 is split into high and low parts so that r keeps its low-order bits.
 * Results below about 1e-307 flush to zero; x is clamped at 709 on the right.
 */
inline simd::Vec exp(simd::Vec x) noexcept {
    using namespace simd;
    const Vec clamped = min(max(x, set1(-708.0)), set1(709.0));
    const Vec n = round(clamped * set1(1.4426950408889634074));
    Vec r = fnmadd(n, set1(6.93147180369123816490e-01), clamped);
    r = fnmadd(n, set1(1.90821492927058770002e-10), r);

    // Estrin's scheme: independent halves run in parallel, unlike Horner's single chain.
    const Vec r2 = r * r;
    const Vec r4 = r2 * r2;
    const Vec p01 = fmadd(r, set1(0.16666666666666413), set1(0.5000000000000011));
    const Vec p23 = fmadd(r, set1(0.008333333333494446), set1(0.04166666666653016));
    const Vec p45 = fmadd(r, set1(0.00019841269506607026), set1(0.0013888888943629925));
    const Vec p67 = fmadd(r, set1(2.7557586353518655e-06), set1(2.480149309902664e-05));
    const Vec p89 = fmadd(r, set1(2.5000066627177132e-08), set1(2.7630248368149673e-07));
    const Vec low = fmadd(p23, r2, p01);
    const Vec high = fmadd(p89, r4, fmadd(p67, r2, p45));
    const Vec p = fmadd(high, r4, low);
    const Vec e = set1(1.0) + fmadd(p, r2, r);

    // Adding 2^52 puts the integer n + 1023 in the low mantissa bits; shifting it
    // left by 52 moves it into the exponent field, which is the double 2^n.
    const Vec two_n = shift_left_52(n + set1(4503599627370496.0 + 1023.0));
    return select(x < set1(-708.0), set1(0.0), e * two_n);
}

/**
 * log(a / b) for positive, normal a and b, with a single division.
 *
 * Split a = ma * 2^ea and b = mb * 2^eb, and rescale so that ma/mb is in [sqrt(1/2), sqrt(2)].
 * With s = (ma - mb) / (ma + mb), log(ma/mb) = 2 * atanh(s) = 2s + 2s^3 p(s^2), |s| <= 0.172,
 * where p is the degree-6 minimax polynomial (relative error 1.2e-18). Near the money the
 * subtraction ma - mb is exact, so no digits are lost where log(a/b) is close to zero.
 */
inline simd::Vec log_ratio(simd::Vec a, simd::Vec b) noexcept {
    using namespace simd;
    const Vec mantissa_bits = set1(std::bit_cast<double>(std::uint64_t{0x000FFFFFFFFFFFFF}));
    const Vec one = set1(1.0), two52 = set1(4503599627370496.0), root2 = set1(1.41421356237309504880);
    Vec ma = bit_or(bit_and(a, mantissa_bits), one);
    const Vec mb = bit_or(bit_and(b, mantissa_bits), one);
    // The exponent biases cancel in the difference.
    Vec e = bit_or(shift_right_52(a), two52) - bit_or(shift_right_52(b), two52);
    const Mask high = ma > root2 * mb, low = root2 * ma < mb;
    ma = select(high, ma * set1(0.5), select(low, ma + ma, ma));
    e = select(high, e + one, select(low, e - one, e));

    const Vec s = (ma - mb) / (ma + mb);
    const Vec z = s * s, z2 = z * z;
    const Vec p01 = fmadd(z, set1(0.1999999999970715), set1(0.3333333333333367));
    const Vec p23 = fmadd(z, set1(0.11111099281555352), set1(0.14285714371239588));
    const Vec p45 = fmadd(z, set1(0.07657017710538412), set1(0.09091782442054153));
    const Vec p = fmadd(fmadd(fmadd(z2, set1(0.07398054695193139), p45), z2, p23), z2, p01);

    const Vec two_s = s + s;
    const Vec tail = fmadd(two_s * z, p, e * set1(1.90821492927058770002e-10));
    return fmadd(e, set1(6.93147180369123816490e-01), two_s + tail);
}

inline simd::Vec log(simd::Vec x) noexcept { return log_ratio(x, simd::set1(1.0)); }

/**
 * Tail of the standard normal without its exponential: N(-a) = exp(-a*a/2) * P(a) / Q(a), a >= 0.
 *
 * Hart's rational approximation (as published in G. West, "Better approximations to
 * cumulative normal functions", 2005). The ratio of leading coefficients is 1/sqrt(2*pi),
 * so P/Q also has the right 1/(a*sqrt(2*pi)) behaviour in the far tail. P and Q are returned
 * separately so that a caller needing several quotients can share one division.
 *
 * Measured against erfc: absolute error at most 2.2e-16 everywhere. Relative error is
 * below 1e-12 up to a = 4, then grows (5e-10 at 6, 8e-9 at 8) because the published
 * coefficients have 15 digits. That matters only for options worth less than 1e-5 of spot.
 */
struct TailRatio { simd::Vec p, q; };

inline TailRatio norm_tail(simd::Vec a) noexcept {
    using namespace simd;
    const Vec a2 = a * a, a4 = a2 * a2;
    const Vec p01 = fmadd(a, set1(221.213596169931), set1(220.206867912376));
    const Vec p23 = fmadd(a, set1(33.912866078383), set1(112.079291497871));
    const Vec p45 = fmadd(a, set1(0.700383064443688), set1(6.37396220353165));
    const Vec p = fmadd(fmadd(a2, set1(3.52624965998911e-02), p45), a4, fmadd(p23, a2, p01));
    const Vec q01 = fmadd(a, set1(793.826512519948), set1(440.413735824752));
    const Vec q23 = fmadd(a, set1(296.564248779674), set1(637.333633378831));
    const Vec q45 = fmadd(a, set1(16.064177579207), set1(86.7807322029461));
    const Vec q67 = fmadd(a, set1(8.83883476483184e-02), set1(1.75566716318264));
    const Vec q = fmadd(fmadd(q67, a2, q45), a4, fmadd(q23, a2, q01));
    return {p, q};
}

/// Standard normal CDF. The small tail is computed; the large side is 1 minus it.
inline simd::Vec norm_cdf(simd::Vec x) noexcept {
    using namespace simd;
    const TailRatio t = norm_tail(abs(x));
    const Vec tail = exp(set1(-0.5) * x * x) * t.p / t.q;
    return select(x > set1(0.0), set1(1.0) - tail, tail);
}

}  // namespace quant::math

#endif  // QUANT_ENGINE_MATH_UTILS_HPP

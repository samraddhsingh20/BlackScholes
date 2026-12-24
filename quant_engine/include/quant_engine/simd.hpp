#ifndef QUANT_ENGINE_SIMD_HPP
#define QUANT_ENGINE_SIMD_HPP

// A thin wrapper over one SIMD register of doubles. The pricing kernel is written
// once against this type and compiled to ARM64 NEON, x86 AVX2, or portable scalar code.
//
//   ISA     register       lanes of double
//   NEON    float64x2_t    2
//   AVX2    __m256d        4
//   scalar  double         1
//
// Define QUANT_FORCE_SCALAR to build the scalar path on any machine.

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>

#if !defined(QUANT_FORCE_SCALAR) && defined(__aarch64__) && defined(__ARM_NEON)
#define QUANT_SIMD_NEON 1
#include <arm_neon.h>
#elif !defined(QUANT_FORCE_SCALAR) && defined(__AVX2__) && defined(__FMA__)
#define QUANT_SIMD_AVX2 1
#include <immintrin.h>
#endif

namespace quant::simd {

#if defined(QUANT_SIMD_NEON)

inline constexpr std::size_t kWidth = 2;
inline constexpr const char* kIsaName = "ARM64 NEON (2 x double)";

struct Vec { float64x2_t v; };
struct Mask { uint64x2_t m; };

inline Vec set1(double x) noexcept { return {vdupq_n_f64(x)}; }
inline Vec load(const double* p) noexcept { return {vld1q_f64(p)}; }
inline void store(double* p, Vec a) noexcept { vst1q_f64(p, a.v); }

inline Vec operator+(Vec a, Vec b) noexcept { return {vaddq_f64(a.v, b.v)}; }
inline Vec operator-(Vec a, Vec b) noexcept { return {vsubq_f64(a.v, b.v)}; }
inline Vec operator*(Vec a, Vec b) noexcept { return {vmulq_f64(a.v, b.v)}; }
inline Vec operator/(Vec a, Vec b) noexcept { return {vdivq_f64(a.v, b.v)}; }
inline Vec operator-(Vec a) noexcept { return {vnegq_f64(a.v)}; }

inline Vec fmadd(Vec a, Vec b, Vec c) noexcept { return {vfmaq_f64(c.v, a.v, b.v)}; }   // a*b + c
inline Vec fnmadd(Vec a, Vec b, Vec c) noexcept { return {vfmsq_f64(c.v, a.v, b.v)}; }  // c - a*b
inline Vec sqrt(Vec a) noexcept { return {vsqrtq_f64(a.v)}; }
inline Vec abs(Vec a) noexcept { return {vabsq_f64(a.v)}; }
inline Vec round(Vec a) noexcept { return {vrndnq_f64(a.v)}; }

inline Mask operator<(Vec a, Vec b) noexcept { return {vcltq_f64(a.v, b.v)}; }
inline Mask operator>(Vec a, Vec b) noexcept { return {vcgtq_f64(a.v, b.v)}; }
inline Mask operator&(Mask a, Mask b) noexcept { return {vandq_u64(a.m, b.m)}; }
inline Vec select(Mask m, Vec a, Vec b) noexcept { return {vbslq_f64(m.m, a.v, b.v)}; }  // m ? a : b

inline Vec bit_and(Vec a, Vec b) noexcept {
    return {vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(a.v), vreinterpretq_u64_f64(b.v)))};
}
inline Vec bit_or(Vec a, Vec b) noexcept {
    return {vreinterpretq_f64_u64(vorrq_u64(vreinterpretq_u64_f64(a.v), vreinterpretq_u64_f64(b.v)))};
}
inline Vec shift_left_52(Vec a) noexcept {
    return {vreinterpretq_f64_u64(vshlq_n_u64(vreinterpretq_u64_f64(a.v), 52))};
}
inline Vec shift_right_52(Vec a) noexcept {
    return {vreinterpretq_f64_u64(vshrq_n_u64(vreinterpretq_u64_f64(a.v), 52))};
}

#elif defined(QUANT_SIMD_AVX2)

inline constexpr std::size_t kWidth = 4;
inline constexpr const char* kIsaName = "x86-64 AVX2 + FMA (4 x double)";

struct Vec { __m256d v; };
struct Mask { __m256d m; };

inline Vec set1(double x) noexcept { return {_mm256_set1_pd(x)}; }
inline Vec load(const double* p) noexcept { return {_mm256_loadu_pd(p)}; }
inline void store(double* p, Vec a) noexcept { _mm256_storeu_pd(p, a.v); }

inline Vec operator+(Vec a, Vec b) noexcept { return {_mm256_add_pd(a.v, b.v)}; }
inline Vec operator-(Vec a, Vec b) noexcept { return {_mm256_sub_pd(a.v, b.v)}; }
inline Vec operator*(Vec a, Vec b) noexcept { return {_mm256_mul_pd(a.v, b.v)}; }
inline Vec operator/(Vec a, Vec b) noexcept { return {_mm256_div_pd(a.v, b.v)}; }
inline Vec operator-(Vec a) noexcept { return {_mm256_xor_pd(a.v, _mm256_set1_pd(-0.0))}; }

inline Vec fmadd(Vec a, Vec b, Vec c) noexcept { return {_mm256_fmadd_pd(a.v, b.v, c.v)}; }
inline Vec fnmadd(Vec a, Vec b, Vec c) noexcept { return {_mm256_fnmadd_pd(a.v, b.v, c.v)}; }
inline Vec sqrt(Vec a) noexcept { return {_mm256_sqrt_pd(a.v)}; }
inline Vec abs(Vec a) noexcept { return {_mm256_andnot_pd(_mm256_set1_pd(-0.0), a.v)}; }
inline Vec round(Vec a) noexcept {
    return {_mm256_round_pd(a.v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)};
}

inline Mask operator<(Vec a, Vec b) noexcept { return {_mm256_cmp_pd(a.v, b.v, _CMP_LT_OQ)}; }
inline Mask operator>(Vec a, Vec b) noexcept { return {_mm256_cmp_pd(a.v, b.v, _CMP_GT_OQ)}; }
inline Mask operator&(Mask a, Mask b) noexcept { return {_mm256_and_pd(a.m, b.m)}; }
inline Vec select(Mask m, Vec a, Vec b) noexcept { return {_mm256_blendv_pd(b.v, a.v, m.m)}; }

inline Vec bit_and(Vec a, Vec b) noexcept { return {_mm256_and_pd(a.v, b.v)}; }
inline Vec bit_or(Vec a, Vec b) noexcept { return {_mm256_or_pd(a.v, b.v)}; }
inline Vec shift_left_52(Vec a) noexcept {
    return {_mm256_castsi256_pd(_mm256_slli_epi64(_mm256_castpd_si256(a.v), 52))};
}
inline Vec shift_right_52(Vec a) noexcept {
    return {_mm256_castsi256_pd(_mm256_srli_epi64(_mm256_castpd_si256(a.v), 52))};
}

#else

inline constexpr std::size_t kWidth = 1;
inline constexpr const char* kIsaName = "portable scalar (1 x double)";

struct Vec { double v; };
struct Mask { bool m; };

inline Vec set1(double x) noexcept { return {x}; }
inline Vec load(const double* p) noexcept { return {*p}; }
inline void store(double* p, Vec a) noexcept { *p = a.v; }

inline Vec operator+(Vec a, Vec b) noexcept { return {a.v + b.v}; }
inline Vec operator-(Vec a, Vec b) noexcept { return {a.v - b.v}; }
inline Vec operator*(Vec a, Vec b) noexcept { return {a.v * b.v}; }
inline Vec operator/(Vec a, Vec b) noexcept { return {a.v / b.v}; }
inline Vec operator-(Vec a) noexcept { return {-a.v}; }

inline Vec fmadd(Vec a, Vec b, Vec c) noexcept { return {a.v * b.v + c.v}; }
inline Vec fnmadd(Vec a, Vec b, Vec c) noexcept { return {c.v - a.v * b.v}; }
inline Vec sqrt(Vec a) noexcept { return {std::sqrt(a.v)}; }
inline Vec abs(Vec a) noexcept { return {std::fabs(a.v)}; }
inline Vec round(Vec a) noexcept { return {std::nearbyint(a.v)}; }

inline Mask operator<(Vec a, Vec b) noexcept { return {a.v < b.v}; }
inline Mask operator>(Vec a, Vec b) noexcept { return {a.v > b.v}; }
inline Mask operator&(Mask a, Mask b) noexcept { return {a.m && b.m}; }
inline Vec select(Mask m, Vec a, Vec b) noexcept { return m.m ? a : b; }

inline std::uint64_t to_bits(Vec a) noexcept { return std::bit_cast<std::uint64_t>(a.v); }
inline Vec from_bits(std::uint64_t b) noexcept { return {std::bit_cast<double>(b)}; }
inline Vec bit_and(Vec a, Vec b) noexcept { return from_bits(to_bits(a) & to_bits(b)); }
inline Vec bit_or(Vec a, Vec b) noexcept { return from_bits(to_bits(a) | to_bits(b)); }
inline Vec shift_left_52(Vec a) noexcept { return from_bits(to_bits(a) << 52); }
inline Vec shift_right_52(Vec a) noexcept { return from_bits(to_bits(a) >> 52); }

#endif

// min/max written with select so that all three back ends treat NaN identically.
inline Vec max(Vec a, Vec b) noexcept { return select(a > b, a, b); }
inline Vec min(Vec a, Vec b) noexcept { return select(a < b, a, b); }

}  // namespace quant::simd

#endif  // QUANT_ENGINE_SIMD_HPP

#ifndef QUANT_ENGINE_CONTRACTS_HPP
#define QUANT_ENGINE_CONTRACTS_HPP

#include <cstddef>
#include <cstdint>
#include <new>
#include <vector>

namespace quant {

enum class OptionType : std::int8_t { Call = 1, Put = -1 };

// 128 bytes is the cache-line size on Apple Silicon and a multiple of the 64 used on x86.
// Aligning every column to it keeps two threads from sharing a line at a block boundary.
inline constexpr std::size_t kCacheLine = 128;

template <typename T, std::size_t Alignment = kCacheLine>
struct AlignedAllocator {
    using value_type = T;

    template <typename U>
    struct rebind { using other = AlignedAllocator<U, Alignment>; };

    AlignedAllocator() noexcept = default;
    template <typename U>
    constexpr AlignedAllocator(const AlignedAllocator<U, Alignment>&) noexcept {}

    T* allocate(std::size_t n) {
        return static_cast<T*>(::operator new(n * sizeof(T), std::align_val_t{Alignment}));
    }
    void deallocate(T* p, std::size_t) noexcept { ::operator delete(p, std::align_val_t{Alignment}); }

    bool operator==(const AlignedAllocator&) const noexcept { return true; }
};

template <typename T>
using AlignedVector = std::vector<T, AlignedAllocator<T>>;

/**
 * Non-owning Structure-of-Arrays view: one pointer per column. The pricer works only on
 * views, so the columns can live in NumPy buffers, an SoA_EuropeanBatch, or anywhere else.
 */
struct EuropeanInputs {
    const double* S;              // spot
    const double* K;              // strike
    const double* T;              // maturity in years
    const std::int8_t* is_call;   // 1 = call, 0 = put
    std::size_t size;
};

struct EuropeanOutputs {
    double* price;
    double* delta{nullptr};  // The five Greek columns are all set, or all null for price only.
    double* gamma{nullptr};
    double* vega{nullptr};
    double* theta{nullptr};
    double* rho{nullptr};
};

// Owning SoA storage for C++ callers.
struct SoA_EuropeanBatch {
    AlignedVector<double> S, K, T;
    AlignedVector<std::int8_t> is_call;
    AlignedVector<double> price, delta, gamma, vega, theta, rho;

    explicit SoA_EuropeanBatch(std::size_t n)
        : S(n), K(n), T(n), is_call(n), price(n), delta(n), gamma(n), vega(n), theta(n), rho(n) {}

    std::size_t size() const noexcept { return S.size(); }
    EuropeanInputs inputs() const noexcept {
        return {S.data(), K.data(), T.data(), is_call.data(), S.size()};
    }
    EuropeanOutputs price_only() noexcept { return {price.data()}; }
    EuropeanOutputs with_greeks() noexcept {
        return {price.data(), delta.data(), gamma.data(), vega.data(), theta.data(), rho.data()};
    }
};

}  // namespace quant

#endif  // QUANT_ENGINE_CONTRACTS_HPP

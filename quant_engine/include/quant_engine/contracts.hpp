#ifndef QUANT_ENGINE_CONTRACTS_HPP
#define QUANT_ENGINE_CONTRACTS_HPP

#include <vector>
#include <cstddef>
#include <new>
#include <memory>
#include <cstdlib>
#include <limits>

namespace quant {

enum class OptionType : int8_t {
    Call = 1,
    Put  = -1
};

// 32-byte aligned allocator compliant with macOS libc++ (requires explicit rebind)
template <typename T, std::size_t Alignment = 32>
struct AlignedAllocator {
    using value_type      = T;
    using pointer         = T*;
    using const_pointer   = const T*;
    using size_type       = std::size_t;
    using difference_type = std::ptrdiff_t;

    // Required by Apple Clang libc++ for allocators with non-type template params
    template <typename U>
    struct rebind {
        using other = AlignedAllocator<U, Alignment>;
    };

    AlignedAllocator() noexcept = default;

    template <typename U>
    constexpr AlignedAllocator(const AlignedAllocator<U, Alignment>&) noexcept {}

    T* allocate(std::size_t n) {
        if (n > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            throw std::bad_alloc();
        }
        void* ptr = nullptr;
#if defined(_MSC_VER)
        ptr = _aligned_malloc(n * sizeof(T), Alignment);
        if (!ptr) throw std::bad_alloc();
#else
        if (posix_memalign(&ptr, Alignment, n * sizeof(T)) != 0) {
            throw std::bad_alloc();
        }
#endif
        return static_cast<T*>(ptr);
    }

    void deallocate(T* p, std::size_t) noexcept {
#if defined(_MSC_VER)
        _aligned_free(p);
#else
        free(p);
#endif
    }

    bool operator==(const AlignedAllocator&) const noexcept { return true; }
    bool operator!=(const AlignedAllocator&) const noexcept { return false; }
};

template <typename T>
using AlignedVector = std::vector<T, AlignedAllocator<T, 32>>;

/**
 * Structure of Arrays (SoA) Layout for batch pricing.
 * Prevents L1/L2 cache misses by packing identical attributes contiguously.
 */
struct SoA_EuropeanBatch {
    std::size_t size{0};
    AlignedVector<double> S;       // Spot Price
    AlignedVector<double> K;       // Strike Price
    AlignedVector<double> T;       // Time to Maturity (Years)
    AlignedVector<double> r;       // Risk-Free Rate
    AlignedVector<double> q;       // Continuous Dividend Yield
    AlignedVector<double> sigma;   // Volatility
    AlignedVector<int8_t> is_call; // 1 for Call, 0 for Put

    // Outputs (Greeks & Price)
    AlignedVector<double> price;
    AlignedVector<double> delta;
    AlignedVector<double> gamma;
    AlignedVector<double> vega;
    AlignedVector<double> theta;
    AlignedVector<double> rho;

    explicit SoA_EuropeanBatch(std::size_t n) : size(n) {
        S.resize(n);
        K.resize(n);
        T.resize(n);
        r.resize(n);
        q.resize(n);
        sigma.resize(n);
        is_call.resize(n);

        price.resize(n);
        delta.resize(n);
        gamma.resize(n);
        vega.resize(n);
        theta.resize(n);
        rho.resize(n);
    }
};

} // namespace quant

#endif // QUANT_ENGINE_CONTRACTS_HPP
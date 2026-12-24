#ifndef QUANT_ENGINE_MARKET_SNAPSHOT_HPP
#define QUANT_ENGINE_MARKET_SNAPSHOT_HPP

#include "contracts.hpp"
#include "volatility_surface.hpp"
#include "yield_curve.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace quant {

/**
 * Finds the interval of a sorted grid that contains x, in constant time.
 *
 * The range is cut into equal buckets narrower than the smallest node spacing, so a bucket
 * holds at most one node. A table gives the interval at the bucket's left edge, and a single
 * comparison settles which side of that node x is on. No branch depends on x.
 * If the nodes are too unevenly spaced for a small table, a branch-free binary search is used.
 *
 * Interval 0 lies left of the first node and interval n right of the last.
 */
class IntervalIndex {
public:
    explicit IntervalIndex(std::vector<double> nodes) : nodes_(std::move(nodes)) {
        const std::size_t n = nodes_.size();
        first_ = nodes_.front();
        double narrowest = nodes_.back() - first_;
        for (std::size_t i = 0; i + 1 < n; ++i) narrowest = std::min(narrowest, nodes_[i + 1] - nodes_[i]);
        const double wanted = n == 1 ? 1.0 : std::ceil(1.01 * (nodes_.back() - first_) / narrowest);
        if (wanted <= kMaxBuckets) {
            const auto buckets = static_cast<std::size_t>(wanted);
            scale_ = n == 1 ? 0.0 : static_cast<double>(buckets) / (nodes_.back() - first_);
            last_bucket_ = static_cast<double>(buckets);
            // Built with the same arithmetic as find(), so rounding cannot put a node in one
            // bucket here and a query equal to it in another there.
            table_.assign(buckets + 1, 0);
            for (double node : nodes_)
                for (std::size_t b = bucket(node) + 1; b < table_.size(); ++b) ++table_[b];
        }
        nodes_.push_back(std::numeric_limits<double>::infinity());  // sentinel for the comparison
    }

    std::size_t intervals() const noexcept { return nodes_.size(); }
    const double* nodes() const noexcept { return nodes_.data(); }

    std::size_t find(double x) const noexcept {
        if (!table_.empty()) {
            const std::size_t i = table_[bucket(x)];
            return i + static_cast<std::size_t>(x >= nodes_[i]);
        }
        std::size_t lo = 0, length = nodes_.size();
        while (length > 1) {
            const std::size_t half = length / 2;
            lo += half * static_cast<std::size_t>(x >= nodes_[lo + half - 1]);
            length -= half;
        }
        return lo;
    }

private:
    static constexpr double kMaxBuckets = 4096;

    std::size_t bucket(double x) const noexcept {
        double b = (x - first_) * scale_;
        b = b > 0.0 ? b : 0.0;  // also sends NaN to bucket 0
        b = b < last_bucket_ ? b : last_bucket_;
        return static_cast<std::size_t>(static_cast<std::int64_t>(b));
    }

    std::vector<double> nodes_;
    std::vector<std::uint32_t> table_;
    double first_{0.0}, scale_{0.0}, last_bucket_{0.0};
};

/**
 * Both curves and the surface, flattened for fast lookup.
 *
 * Merge the maturity nodes of all three objects. Between two merged nodes and two strikes,
 *   r = r0 + r1 T,   q = q0 + q1 T,   sigma = v0 + v1 T + v2 K + v3 T K
 * exactly, because each interpolation is (bi)linear there. The eight coefficients of a cell
 * share one 64-byte cache line, so a contract costs two index lookups and one cache line in
 * place of four separate searches. Outer cells have zero slope, which is flat extrapolation.
 */
class MarketSnapshot {
public:
    MarketSnapshot(const YieldCurve& discount, const YieldCurve& dividend, const VolatilitySurface& surface)
        : maturities_(merge(discount.tenors(), dividend.tenors(), surface.tenors())), strikes_(surface.strikes()) {
        const std::size_t nT = maturities_.intervals(), nK = strikes_.intervals();
        cells_.resize(nT * nK);
        for (std::size_t i = 0; i < nT; ++i) {
            const Span t = span(maturities_, i);
            for (std::size_t j = 0; j < nK; ++j) {
                const Span k = span(strikes_, j);
                Cell& c = cells_[i * nK + j];
                line(t, discount.get_rate(t.a), discount.get_rate(t.b), c.r0, c.r1);
                line(t, dividend.get_rate(t.a), dividend.get_rate(t.b), c.q0, c.q1);
                // Linear in K at each end of the maturity interval, then linear in T.
                double a0, a1, b0, b1;
                line(k, surface.get_volatility(t.a, k.a), surface.get_volatility(t.a, k.b), a0, a1);
                line(k, surface.get_volatility(t.b, k.a), surface.get_volatility(t.b, k.b), b0, b1);
                line(t, a0, b0, c.v0, c.v1);
                line(t, a1, b1, c.v2, c.v3);
            }
        }
    }

    void lookup(double T, double K, double& r, double& q, double& sigma) const noexcept {
        const Cell& c = cells_[maturities_.find(T) * strikes_.intervals() + strikes_.find(K)];
        r = c.r0 + c.r1 * T;
        q = c.q0 + c.q1 * T;
        sigma = (c.v0 + c.v1 * T) + (c.v2 + c.v3 * T) * K;
    }

private:
    struct alignas(64) Cell { double r0, r1, q0, q1, v0, v1, v2, v3; };
    struct Span { double a, b; };

    static std::vector<double> merge(const std::vector<double>& a, const std::vector<double>& b,
                                     const std::vector<double>& c) {
        std::vector<double> all(a);
        all.insert(all.end(), b.begin(), b.end());
        all.insert(all.end(), c.begin(), c.end());
        std::sort(all.begin(), all.end());
        all.erase(std::unique(all.begin(), all.end()), all.end());
        return all;
    }
    static Span span(const IntervalIndex& axis, std::size_t i) noexcept {
        const std::size_t last = axis.intervals() - 2;  // index of the last real node
        return {axis.nodes()[i == 0 ? 0 : i - 1], axis.nodes()[std::min(i, last)]};
    }
    static void line(Span x, double fa, double fb, double& intercept, double& slope) noexcept {
        slope = x.b > x.a ? (fb - fa) / (x.b - x.a) : 0.0;
        intercept = fa - slope * x.a;
    }

    IntervalIndex maturities_, strikes_;
    AlignedVector<Cell> cells_;
};

}  // namespace quant

#endif  // QUANT_ENGINE_MARKET_SNAPSHOT_HPP

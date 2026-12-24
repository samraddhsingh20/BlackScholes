#ifndef QUANT_ENGINE_INTERPOLATION_HPP
#define QUANT_ENGINE_INTERPOLATION_HPP

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace quant {

// Position of a query point on an axis: value = (1 - w) * node[lo] + w * node[hi].
struct Bracket {
    std::size_t lo;
    std::size_t hi;
    double w;
};

/**
 * A strictly increasing grid. locate() gives the bracketing interval, with flat
 * extrapolation outside the grid. The search has no data-dependent branch, because
 * contracts arrive in arbitrary order and mispredictions would dominate the lookup.
 * The batch pricer uses MarketSnapshot instead, which is faster and gives the same values.
 */
class Axis {
public:
    Axis(std::vector<double> nodes, const std::string& name) : nodes_(std::move(nodes)) {
        if (nodes_.empty()) throw std::invalid_argument(name + " must not be empty.");
        for (std::size_t i = 0; i < nodes_.size(); ++i) {
            if (!std::isfinite(nodes_[i])) throw std::invalid_argument(name + " must be finite.");
            if (i > 0 && !(nodes_[i] > nodes_[i - 1]))
                throw std::invalid_argument(name + " must be strictly increasing.");
        }
        for (std::size_t i = 0; i + 1 < nodes_.size(); ++i)
            inverse_width_.push_back(1.0 / (nodes_[i + 1] - nodes_[i]));
    }

    std::size_t size() const noexcept { return nodes_.size(); }
    const std::vector<double>& nodes() const noexcept { return nodes_; }

    Bracket locate(double x) const noexcept {
        if (nodes_.size() == 1) return {0, 0, 0.0};
        std::size_t lo = 0;
        std::size_t length = nodes_.size() - 1;
        while (length > 1) {
            const std::size_t half = length / 2;
            lo += half * static_cast<std::size_t>(x >= nodes_[lo + half]);
            length -= half;
        }
        double w = (x - nodes_[lo]) * inverse_width_[lo];
        w = w < 0.0 ? 0.0 : w;
        w = w > 1.0 ? 1.0 : w;
        return {lo, lo + 1, w};
    }

private:
    std::vector<double> nodes_;
    std::vector<double> inverse_width_;
};

}  // namespace quant

#endif  // QUANT_ENGINE_INTERPOLATION_HPP

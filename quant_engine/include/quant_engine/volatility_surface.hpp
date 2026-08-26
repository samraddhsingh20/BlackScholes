#ifndef QUANT_ENGINE_VOLATILITY_SURFACE_HPP
#define QUANT_ENGINE_VOLATILITY_SURFACE_HPP

#include <vector>
#include <algorithm>
#include <stdexcept>

namespace quant {

class VolatilitySurface {
private:
    std::vector<double> tenors_;  // Time to maturity (T)
    std::vector<double> strikes_; // Strike prices (K)
    std::vector<std::vector<double>> vol_matrix_; // vol_matrix[tenor_idx][strike_idx]

public:
    VolatilitySurface(const std::vector<double>& tenors, 
                      const std::vector<double>& strikes, 
                      const std::vector<std::vector<double>>& vol_matrix)
        : tenors_(tenors), strikes_(strikes), vol_matrix_(vol_matrix) 
    {
        if (tenors_.empty() || strikes_.empty() || vol_matrix_.size() != tenors_.size()) {
            throw std::invalid_argument("Invalid volatility surface dimensions.");
        }
    }

    /**
     * Performs 2D Bilinear Interpolation to extract exact implied volatility.
     * Uses flat extrapolation if T or K fall outside the bounds of the market grid.
     */
    double get_volatility(double T, double K) const noexcept {
        // 1. Locate Time (Tenor) bounds
        double t_val = std::clamp(T, tenors_.front(), tenors_.back());
        auto it_T = std::lower_bound(tenors_.begin(), tenors_.end(), t_val);
        std::size_t t_idx1 = std::distance(tenors_.begin(), it_T);
        if (t_idx1 == 0) t_idx1 = 1;
        std::size_t t_idx0 = t_idx1 - 1;

        // 2. Locate Strike bounds
        double k_val = std::clamp(K, strikes_.front(), strikes_.back());
        auto it_K = std::lower_bound(strikes_.begin(), strikes_.end(), k_val);
        std::size_t k_idx1 = std::distance(strikes_.begin(), it_K);
        if (k_idx1 == 0) k_idx1 = 1;
        std::size_t k_idx0 = k_idx1 - 1;

        // 3. Extract the 4 surrounding volatility points from the matrix
        double v00 = vol_matrix_[t_idx0][k_idx0];
        double v01 = vol_matrix_[t_idx0][k_idx1];
        double v10 = vol_matrix_[t_idx1][k_idx0];
        double v11 = vol_matrix_[t_idx1][k_idx1];

        // 4. Bilinear Interpolation Math
        double t_weight = (t_val - tenors_[t_idx0]) / (tenors_[t_idx1] - tenors_[t_idx0]);
        double k_weight = (k_val - strikes_[k_idx0]) / (strikes_[k_idx1] - strikes_[k_idx0]);

        double v0_interp = v00 + k_weight * (v01 - v00); // Interpolate across strikes at t0
        double v1_interp = v10 + k_weight * (v11 - v10); // Interpolate across strikes at t1

        return v0_interp + t_weight * (v1_interp - v0_interp); // Interpolate across time
    }
};

} // namespace quant

#endif // QUANT_ENGINE_VOLATILITY_SURFACE_HPP
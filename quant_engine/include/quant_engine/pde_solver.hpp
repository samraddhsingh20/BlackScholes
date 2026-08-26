#ifndef QUANT_ENGINE_PDE_SOLVER_HPP
#define QUANT_ENGINE_PDE_SOLVER_HPP

#include "contracts.hpp"
#include <vector>
#include <cmath>
#include <algorithm>

namespace quant {

class AmericanPDESolver {
public:
    /**
     * Solves for American Call/Put options using Crank-Nicolson + PSOR algorithm.
     */
    static double price_american_option(
        double S0, double K, double T, double r, double q, double sigma,
        OptionType type, int N_S = 200, int N_T = 200, double omega = 1.35) 
    {
        const double S_max = 4.0 * S0;
        const double dS = S_max / N_S;
        const double dt = T / N_T;

        std::vector<double> S(N_S + 1);
        std::vector<double> payoff(N_S + 1);
        std::vector<double> V(N_S + 1);
        std::vector<double> V_new(N_S + 1);

        // Initialize spatial grid and early exercise payoff boundary
        for (int i = 0; i <= N_S; ++i) {
            S[i] = i * dS;
            if (type == OptionType::Call) {
                payoff[i] = std::max(0.0, S[i] - K);
            } else {
                payoff[i] = std::max(0.0, K - S[i]);
            }
            V[i] = payoff[i];
        }

        // Crank-Nicolson tridiagonal matrix coefficients (interior nodes 1 to N_S-1)
        std::vector<double> alpha(N_S + 1), beta(N_S + 1), gamma(N_S + 1);
        for (int i = 1; i < N_S; ++i) {
            double i_sq   = static_cast<double>(i * i);
            double sig_sq = sigma * sigma;
            
            alpha[i] =  0.25 * dt * (sig_sq * i_sq - (r - q) * i);
            beta[i]  = -0.50 * dt * (sig_sq * i_sq + r);
            gamma[i] =  0.25 * dt * (sig_sq * i_sq + (r - q) * i);
        }

        std::vector<double> rhs(N_S + 1);

        // Backward time-stepping with PSOR
        for (int t = 0; t < N_T; ++t) {
            // Warm-start from previous time step
            V_new = V;

            // Apply American boundary conditions at edges
            if (type == OptionType::Call) {
                V_new[0]   = 0.0;
                double eur_bound = S_max * std::exp(-q * (t + 1) * dt) - K * std::exp(-r * (t + 1) * dt);
                V_new[N_S] = std::max(payoff[N_S], eur_bound);
            } else {
                V_new[0]   = K; // Optimal early exercise at S=0 for American Put
                V_new[N_S] = 0.0;
            }

            // Precompute explicit RHS once per time step (V is invariant during SOR iteration)
            for (int i = 1; i < N_S; ++i) {
                rhs[i] = alpha[i] * V[i - 1] 
                       + (1.0 + beta[i]) * V[i] 
                       + gamma[i] * V[i + 1];
            }

            // PSOR Iterative Solver for Linear Complementarity Problem (LCP)
            double error = 1.0;
            const double tolerance = 1e-7;
            int iter = 0;
            const int max_iter = 1000;

            while (error > tolerance && iter < max_iter) {
                error = 0.0;
                for (int i = 1; i < N_S; ++i) {
                    // Gauss-Seidel update using latest available V_new values
                    double z = (rhs[i] + alpha[i] * V_new[i - 1] + gamma[i] * V_new[i + 1]) 
                             / (1.0 - beta[i]);
                    
                    // Successive Over-Relaxation (SOR) step
                    double v_relaxed = V_new[i] + omega * (z - V_new[i]);
                    
                    // Enforce American early-exercise obstacle constraint
                    double v_projected = std::max(payoff[i], v_relaxed);

                    error += std::abs(v_projected - V_new[i]);
                    V_new[i] = v_projected;
                }
                iter++;
            }
            V = V_new;
        }

        // Linear interpolation to extract price at exact S0
        int idx = static_cast<int>(S0 / dS);
        if (idx >= N_S) return V[N_S];
        double weight = (S0 - S[idx]) / dS;
        return V[idx] * (1.0 - weight) + V[idx + 1] * weight;
    }
};

} // namespace quant

#endif // QUANT_ENGINE_PDE_SOLVER_HPP
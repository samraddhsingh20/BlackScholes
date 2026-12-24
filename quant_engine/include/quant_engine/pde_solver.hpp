#ifndef QUANT_ENGINE_PDE_SOLVER_HPP
#define QUANT_ENGINE_PDE_SOLVER_HPP

#include "aad_pricer.hpp"
#include "contracts.hpp"
#include "volatility_surface.hpp"
#include "yield_curve.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace quant {

struct PdeSettings {
    int space_steps{400};
    int time_steps{400};
    int rannacher_steps{2};   // leading CN steps replaced by two implicit half steps each
    double omega{0.0};        // SOR relaxation in (0, 2); 0 picks Young's formula per step
    double tolerance{1e-10};  // largest change in one sweep, relative to the strike
    int max_iterations{10000};
};

struct AmericanResult {
    double price;                   // European closed form + early-exercise premium
    double early_exercise_premium;  // American grid - European grid, same mesh
    double american_grid;
    double european_grid;
    double european_closed_form;
    double delta, gamma;            // read off the American grid
    double exercise_boundary;       // critical spot today; NaN if no exercise region
    double average_iterations;      // PSOR sweeps per time step, American solve
};

/**
 * American options by finite differences.
 *
 *   dV/dtau = 1/2 sigma^2 S^2 V_SS + (r - q) S V_S - r V      (tau = time to maturity)
 *
 * The holder may exercise at any time, so V must also stay above the payoff g. That gives a
 * linear complementarity problem at each step:  A V >= b,  V >= g,  (A V - b).(V - g) = 0.
 * Projected SOR solves it: an ordinary SOR sweep in which each updated value is replaced
 * by max(value, payoff).
 *
 *   Time:  Crank-Nicolson, after a short fully implicit start (Rannacher) that damps the
 *          oscillations Crank-Nicolson would otherwise carry from the kink in the payoff.
 *   Space: uniform in S, with the strike exactly on a node.
 *          Convergence is second order for smooth problems. If sigma^2 is small against r, the
 *          exercise boundary sits very close to the strike and needs a finer mesh.
 *   Price: the European option is solved on the same mesh and the difference is added to
 *          the closed form. Most of the discretisation error cancels (a control variate).
 */
class AmericanPDESolver {
public:
    // Constant rates.
    static AmericanResult solve(double S0, double K, double T, double r, double q, double sigma,
                                OptionType type, const PdeSettings& settings = {}) {
        return solve(S0, K, T, type, YieldCurve::flat(r), YieldCurve::flat(q), sigma, settings);
    }

    // Rates from the curves, applied step by step as forward rates. The volatility is the
    // surface's sigma(T, K), held constant in time and spot: this is not a local-vol model.
    static AmericanResult solve(double S0, double K, double T, OptionType type,
                                const YieldCurve& discount, const YieldCurve& dividend,
                                const VolatilitySurface& surface, const PdeSettings& settings = {}) {
        return solve(S0, K, T, type, discount, dividend, surface.get_volatility(T, K), settings);
    }

    static AmericanResult solve(double S0, double K, double T, OptionType type,
                                const YieldCurve& discount, const YieldCurve& dividend, double sigma,
                                const PdeSettings& settings = {}) {
        validate(S0, K, T, sigma, settings);
        const Grid grid = make_grid(S0, K, T, sigma, type, settings.space_steps);
        const std::vector<Step> steps = make_steps(T, discount, dividend, settings);

        long sweeps = 0, unused = 0;
        const std::vector<double> american = march(grid, steps, sigma, type, true, settings, sweeps);
        const std::vector<double> european = march(grid, steps, sigma, type, false, settings, unused);
        const Local am = interpolate(grid, american, S0);
        const Local eu = interpolate(grid, european, S0);

        AmericanResult out{};
        out.american_grid = am.value;
        out.european_grid = eu.value;
        out.early_exercise_premium = std::max(0.0, am.value - eu.value);
        out.european_closed_form = black_scholes(S0, K, T, discount.get_rate(T),
                                                 dividend.get_rate(T), sigma, type);
        const double w = sign(type);
        out.price = std::max(out.european_closed_form + out.early_exercise_premium, w * (S0 - K));
        out.delta = am.delta;
        out.gamma = am.gamma;
        out.exercise_boundary = boundary(grid, american, type);
        out.average_iterations = static_cast<double>(sweeps) / static_cast<double>(steps.size());
        return out;
    }

private:
    struct Grid { double K, dS; std::vector<double> S, payoff; };
    struct Step { double dt, theta, r, q, df_r_end, df_q_end; };
    struct Local { double value, delta, gamma; };

    static double sign(OptionType type) { return type == OptionType::Call ? 1.0 : -1.0; }

    static void validate(double S0, double K, double T, double sigma, const PdeSettings& s) {
        const bool finite = std::isfinite(S0) && std::isfinite(K) && std::isfinite(T) && std::isfinite(sigma);
        if (!finite || S0 <= 0.0 || K <= 0.0 || T <= 0.0 || sigma <= 0.0)
            throw std::invalid_argument("S0, K, T and sigma must be finite and positive.");
        if (s.space_steps < 10 || s.time_steps < 1 || s.rannacher_steps < 0 || s.max_iterations < 1)
            throw std::invalid_argument("Grid settings are too small.");
        if (s.omega < 0.0 || s.omega >= 2.0 || !(s.tolerance > 0.0))
            throw std::invalid_argument("omega must be in (0, 2), or 0 for automatic; tolerance > 0.");
    }

    static Grid make_grid(double S0, double K, double T, double sigma, OptionType type, int n) {
        // Reach about five standard deviations above the larger of spot and strike.
        const double reach = std::clamp(std::exp(5.0 * sigma * std::sqrt(T)), 2.0, 8.0);
        const double target = std::max(S0, K) * reach;
        const double strike_node = std::max(1.0, std::round(K / (target / n)));
        Grid g;
        g.K = K;
        g.dS = K / strike_node;
        for (int i = 0; i <= n || g.S.back() < target; ++i) {
            g.S.push_back(i * g.dS);
            g.payoff.push_back(std::max(0.0, sign(type) * (g.S.back() - K)));
        }
        return g;
    }

    // Steps run from maturity (tau = 0) back to today (tau = T). Step [tau0, tau1] covers the
    // calendar interval [T - tau1, T - tau0], and uses the average forward rates over it.
    static std::vector<Step> make_steps(double T, const YieldCurve& discount,
                                        const YieldCurve& dividend, const PdeSettings& s) {
        std::vector<Step> steps;
        double int_r = 0.0, int_q = 0.0;  // rates integrated from calendar time T - tau to T
        const auto add = [&](double tau0, double tau1, double theta) {
            const double t0 = std::max(0.0, T - tau1), t1 = T - tau0, dt = tau1 - tau0;
            const double r = discount.get_forward_rate(t0, t1), q = dividend.get_forward_rate(t0, t1);
            int_r += r * dt;
            int_q += q * dt;
            steps.push_back({dt, theta, r, q, std::exp(-int_r), std::exp(-int_q)});
        };
        const double dt = T / s.time_steps;
        for (int m = 0; m < s.time_steps; ++m) {
            const double tau0 = m * dt, tau1 = (m + 1 == s.time_steps) ? T : (m + 1) * dt;
            if (m < s.rannacher_steps) {
                const double mid = 0.5 * (tau0 + tau1);
                add(tau0, mid, 1.0);
                add(mid, tau1, 1.0);
            } else {
                add(tau0, tau1, 0.5);
            }
        }
        return steps;
    }

    static std::vector<double> march(const Grid& g, const std::vector<Step>& steps, double sigma,
                                     OptionType type, bool american, const PdeSettings& s, long& sweeps) {
        const std::size_t N = g.S.size() - 1;
        const double K = g.K;
        const double tolerance = s.tolerance * K;
        std::vector<double> V = g.payoff, rhs(N + 1), lower(N + 1), inverse_diag(N + 1), upper(N + 1);

        for (const Step& step : steps) {
            // Spatial operator at node i, where S = i dS:
            //   a V[i-1] + b V[i] + c V[i+1],  a, c = (sigma^2 i^2 -/+ (r - q) i) / 2,  b = -(sigma^2 i^2 + r)
            double jacobi = 0.0;
            const double implicit = step.theta * step.dt, explicit_ = (1.0 - step.theta) * step.dt;
            for (std::size_t i = 1; i < N; ++i) {
                const double x = static_cast<double>(i);
                const double diffusion = sigma * sigma * x * x, drift = (step.r - step.q) * x;
                const double a = 0.5 * (diffusion - drift), c = 0.5 * (diffusion + drift);
                const double b = -(diffusion + step.r);
                rhs[i] = V[i] + explicit_ * (a * V[i - 1] + b * V[i] + c * V[i + 1]);
                lower[i] = implicit * a;
                inverse_diag[i] = 1.0 / (1.0 - implicit * b);
                upper[i] = implicit * c;
                jacobi = std::max(jacobi, 2.0 * std::sqrt(std::max(0.0, lower[i] * upper[i])) * inverse_diag[i]);
            }

            // Far boundaries: the discounted forward intrinsic, or immediate exercise if larger.
            const double w = sign(type);
            for (const std::size_t i : {std::size_t{0}, N}) {
                const double hold = std::max(0.0, w * (g.S[i] * step.df_q_end - K * step.df_r_end));
                V[i] = american ? std::max(hold, g.payoff[i]) : hold;
            }

            // Young's optimal relaxation for a tridiagonal system, from a bound on the spectral
            // radius of the Jacobi iteration. The projection makes it a good guess, not optimal.
            const double omega =
                s.omega > 0.0 ? s.omega : 2.0 / (1.0 + std::sqrt(std::max(1e-12, 1.0 - jacobi * jacobi)));

            double change = std::numeric_limits<double>::infinity();
            int iteration = 0;
            while (change > tolerance) {
                if (++iteration > s.max_iterations)
                    throw std::runtime_error("PSOR did not converge; refine the grid or relax the tolerance.");
                change = 0.0;
                for (std::size_t i = 1; i < N; ++i) {
                    const double gauss_seidel =
                        (rhs[i] + lower[i] * V[i - 1] + upper[i] * V[i + 1]) * inverse_diag[i];
                    double next = V[i] + omega * (gauss_seidel - V[i]);
                    if (american) next = std::max(next, g.payoff[i]);
                    change = std::max(change, std::fabs(next - V[i]));
                    V[i] = next;
                }
            }
            sweeps += iteration;
        }
        return V;
    }

    // Quadratic through the three nodes nearest S0, differentiated for delta and gamma.
    static Local interpolate(const Grid& g, const std::vector<double>& V, double S0) {
        const std::size_t last = g.S.size() - 1;
        const std::size_t i = std::clamp(static_cast<std::size_t>(std::lround(S0 / g.dS)), std::size_t{1}, last - 1);
        const double x = (S0 - g.S[i]) / g.dS;
        const double slope = 0.5 * (V[i + 1] - V[i - 1]);
        const double curvature = V[i + 1] - 2.0 * V[i] + V[i - 1];
        return {V[i] + x * slope + 0.5 * x * x * curvature, (slope + x * curvature) / g.dS,
                curvature / (g.dS * g.dS)};
    }

    // Edge of the region where holding is worth no more than exercising. Accurate to one node.
    static double boundary(const Grid& g, const std::vector<double>& V, OptionType type) {
        double edge = std::numeric_limits<double>::quiet_NaN();
        const std::size_t N = g.S.size() - 1;
        for (std::size_t i = 1; i < N; ++i) {
            if (g.payoff[i] <= 0.0 || V[i] > g.payoff[i]) continue;
            edge = g.S[i];
            if (type == OptionType::Call) break;  // first exercised node; for a put, the last
        }
        return edge;
    }
};

}  // namespace quant

#endif  // QUANT_ENGINE_PDE_SOLVER_HPP

#ifndef QUANT_ENGINE_PDE_SOLVER_HPP
#define QUANT_ENGINE_PDE_SOLVER_HPP

#include "aad_pricer.hpp"
#include "contracts.hpp"
#include "simd.hpp"
#include "volatility_surface.hpp"
#include "yield_curve.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace quant {

struct PdeSettings {
    int space_steps{200};
    int time_steps{100};
    int rannacher_steps{2};  // leading CN steps replaced by two implicit half steps each
    double omega{0.0};       // SOR relaxation in (0, 2); 0 picks Young's formula per step
    double tolerance{1e-9};  // largest change in one sweep, relative to the strike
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
    double average_iterations;      // PSOR sweeps per time step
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
 *   Space: S = K + c sinh(x) with x uniform. Nodes crowd around the strike, where the payoff
 *          has its kink and the exercise boundary lies, and the strike is itself a node.
 *   Time:  Crank-Nicolson with steps that grow linearly, tau_m = T (m/M)^2, because the
 *          exercise boundary moves like sqrt(tau) near maturity. The first steps are fully
 *          implicit (Rannacher), which damps the oscillations the payoff kink would cause.
 *   Sweep: red-black order. Even nodes depend only on odd ones and vice versa, so each half
 *          sweep is a plain SIMD loop. Node-by-node order would be a serial dependency chain.
 *   Start: each step starts from a linear extrapolation of the previous two, which is
 *          closer to the answer than the previous step and saves sweeps.
 *   Price: the European option is solved on the same mesh (a direct tridiagonal solve) and
 *          the difference is added to the closed form. Most of the error cancels.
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

        long sweeps = 0;
        const std::vector<double> american = march(grid, steps, type, true, settings, sweeps);
        const std::vector<double> european = march(grid, steps, type, false, settings, sweeps);
        const Local am = interpolate(grid, american, S0);
        const Local eu = interpolate(grid, european, S0);

        AmericanResult out{};
        out.american_grid = am.value;
        out.european_grid = eu.value;
        out.early_exercise_premium = std::max(0.0, am.value - eu.value);
        out.european_closed_form = black_scholes(S0, K, T, discount.get_rate(T),
                                                 dividend.get_rate(T), sigma, type);
        out.price = std::clamp(out.european_closed_form + out.early_exercise_premium,
                               std::max(0.0, sign(type) * (S0 - K)), upper_bound(S0, K, steps, type));
        out.delta = am.delta;
        out.gamma = am.gamma;
        out.exercise_boundary = boundary(grid, american, type);
        out.average_iterations = static_cast<double>(sweeps) / static_cast<double>(steps.size());
        return out;
    }

private:
    // At node i the operator is a V[i-1] + b V[i] + c V[i+1], with
    //   a = diffusion_lower - (r - q) drift_lower,   c = diffusion_upper + (r - q) drift_upper,
    //   b = -(a + c) - r,
    // so the mesh-dependent parts are computed once and the rates enter per step.
    struct Grid {
        double K;
        std::vector<double> S, payoff, diffusion_lower, diffusion_upper, drift_lower, drift_upper;
    };
    struct Step { double dt, theta, r, q, df_r_end, df_q_end; };
    struct Local { double value, delta, gamma; };

    // A call is worth at most the stock delivered at the best exercise date, S0 exp(-int q); a put
    // at most the strike paid then, K exp(-int r). It only binds at extreme volatility, where the
    // grid cannot reach far enough and the control variate over-corrects.
    static double upper_bound(double S0, double K, const std::vector<Step>& steps, OptionType type) {
        const bool call = type == OptionType::Call;
        const auto df = [&](const Step& s) { return call ? s.df_q_end : s.df_r_end; };
        const double to_maturity = df(steps.back());
        double best = std::max(1.0, to_maturity);  // exercise now, or at maturity
        for (const Step& s : steps) best = std::max(best, to_maturity / df(s));
        return (call ? S0 : K) * best;
    }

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
        // Reach about five standard deviations above the larger of spot and strike. The width c
        // of the dense region is a fraction of one standard deviation of the terminal price.
        const double sd = sigma * std::sqrt(T);
        const double top = std::max(S0, K) * std::clamp(std::exp(5.0 * sd), 1.5, 50.0);
        const double c = K * std::clamp(sd, 0.02, 0.5);
        const double x_low = std::asinh(-K / c), x_high = std::asinh((top - K) / c);
        const int below = std::clamp(static_cast<int>(std::lround(n * -x_low / (x_high - x_low))), 2, n - 2);

        Grid g;
        g.K = K;
        g.S.resize(static_cast<std::size_t>(n) + 1);
        for (int i = 0; i <= n; ++i)
            g.S[static_cast<std::size_t>(i)] =
                K + c * std::sinh(i <= below ? x_low * (below - i) / below : x_high * (i - below) / (n - below));
        g.S.front() = 0.0;
        g.S[static_cast<std::size_t>(below)] = K;

        const std::size_t size = g.S.size();
        for (double S : g.S) g.payoff.push_back(std::max(0.0, sign(type) * (S - K)));
        g.diffusion_lower.assign(size, 0.0);
        g.diffusion_upper.assign(size, 0.0);
        g.drift_lower.assign(size, 0.0);
        g.drift_upper.assign(size, 0.0);
        for (std::size_t i = 1; i + 1 < size; ++i) {
            // Three-point derivatives on unequal spacing; both are exact for quadratics.
            const double S = g.S[i], hm = S - g.S[i - 1], hp = g.S[i + 1] - S;
            const double variance = sigma * sigma * S * S;
            g.diffusion_lower[i] = variance / (hm * (hm + hp));
            g.diffusion_upper[i] = variance / (hp * (hm + hp));
            g.drift_lower[i] = S * hp / (hm * (hm + hp));
            g.drift_upper[i] = S * hm / (hp * (hm + hp));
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
        const auto tau = [&](int m) {
            const double u = static_cast<double>(m) / s.time_steps;
            return m == s.time_steps ? T : T * u * u;
        };
        for (int m = 0; m < s.time_steps; ++m) {
            if (m < s.rannacher_steps) {
                const double mid = 0.5 * (tau(m) + tau(m + 1));
                add(tau(m), mid, 1.0);
                add(mid, tau(m + 1), 1.0);
            } else {
                add(tau(m), tau(m + 1), 0.5);
            }
        }
        return steps;
    }

    // The tridiagonal system of one step, normalised so that the diagonal is 1:
    //   V[i] = rhs[i] + lower[i] V[i-1] + upper[i] V[i+1]
    struct System {
        std::vector<double> rhs, lower, upper;
        explicit System(std::size_t n) : rhs(n), lower(n), upper(n) {}
    };

    // Fills the system and returns a bound on the spectral radius of its Jacobi iteration.
    static double assemble(const Grid& g, const Step& step, const std::vector<double>& V, System& sys) {
        const std::size_t N = V.size() - 1;
        const double carry = step.r - step.q;
        const double implicit = step.theta * step.dt, explicit_ = (1.0 - step.theta) * step.dt;
        double radius_squared = 0.0;
        for (std::size_t i = 1; i < N; ++i) {
            double a = g.diffusion_lower[i] - carry * g.drift_lower[i];
            double c = g.diffusion_upper[i] + carry * g.drift_upper[i];
            // Where drift swamps diffusion, central differences make a coefficient negative. The
            // matrix is then no longer an M-matrix: prices can oscillate and PSOR can diverge.
            // Those nodes use a one-sided (upwind) drift, which is first order but always stable.
            if (a < 0.0) {
                a = g.diffusion_lower[i];
                c = g.diffusion_upper[i] + carry * g.S[i] / (g.S[i + 1] - g.S[i]);
            } else if (c < 0.0) {
                c = g.diffusion_upper[i];
                a = g.diffusion_lower[i] - carry * g.S[i] / (g.S[i] - g.S[i - 1]);
            }
            const double b = -(a + c) - step.r;
            const double inverse = 1.0 / (1.0 - implicit * b);
            sys.rhs[i] = (V[i] + explicit_ * (a * V[i - 1] + b * V[i] + c * V[i + 1])) * inverse;
            sys.lower[i] = implicit * a * inverse;
            sys.upper[i] = implicit * c * inverse;
            radius_squared = std::max(radius_squared, 4.0 * sys.lower[i] * sys.upper[i]);
        }
        return std::sqrt(radius_squared);
    }

    static std::vector<double> march(const Grid& g, const std::vector<Step>& steps, OptionType type,
                                     bool american, const PdeSettings& s, long& sweeps) {
        const std::size_t N = g.S.size() - 1;
        const double w = sign(type);
        std::vector<double> V = g.payoff, previous = V, next(N + 1);
        System sys(N + 1);
        double previous_dt = 0.0;

        for (const Step& step : steps) {
            const double radius = assemble(g, step, V, sys);

            // Far boundaries: the discounted forward intrinsic, or immediate exercise if larger.
            for (const std::size_t i : {std::size_t{0}, N}) {
                const double hold = std::max(0.0, w * (g.S[i] * step.df_q_end - g.K * step.df_r_end));
                next[i] = american ? std::max(hold, g.payoff[i]) : hold;
            }
            if (american) {
                const double growth = previous_dt > 0.0 ? step.dt / previous_dt : 0.0;
                for (std::size_t i = 1; i < N; ++i)
                    next[i] = std::max(g.payoff[i], V[i] + growth * (V[i] - previous[i]));
                sweeps += projected_sor(sys, g.payoff, radius, s, s.tolerance * g.K, next);
            } else {
                solve_tridiagonal(sys, next);
            }
            previous.swap(V);
            V.swap(next);
            previous_dt = step.dt;
        }
        return V;
    }

    static int projected_sor(const System& sys, const std::vector<double>& payoff, double radius,
                             const PdeSettings& s, double tolerance, std::vector<double>& V) {
        // Young's optimal relaxation for a tridiagonal system. The projection makes it a good
        // guess, not optimal.
        const double omega =
            s.omega > 0.0 ? s.omega : 2.0 / (1.0 + std::sqrt(std::max(1e-12, 1.0 - radius * radius)));

        // Red-black: gather odd and even nodes into separate contiguous arrays, so that a half
        // sweep loads whole registers. Even node 2j has odd neighbours j-1 and j; odd node
        // 2j+1 has even neighbours j and j+1.
        const std::size_t size = V.size();
        Half even(size, 0, sys, payoff, V), odd(size, 1, sys, payoff, V);
        const std::size_t last = size - 1;
        for (int iteration = 1; iteration <= s.max_iterations; ++iteration) {
            const double a = relax(odd, even.V.data(), 0, 0, last / 2, omega);
            const double b = relax(even, odd.V.data(), 1, 1, (last + 1) / 2, omega);
            if (std::max(a, b) <= tolerance) {
                for (std::size_t i = 1; i < last; ++i) V[i] = (i % 2 ? odd : even).V[i / 2];
                return iteration;
            }
        }
        throw std::runtime_error("PSOR did not converge; relax the tolerance or allow more iterations.");
    }

    struct Half {
        std::vector<double> V, rhs, lower, upper, payoff;
        Half(std::size_t size, std::size_t first, const System& sys, const std::vector<double>& g,
             const std::vector<double>& start) {
            for (std::size_t i = first; i < size; i += 2) {
                V.push_back(start[i]);
                rhs.push_back(sys.rhs[i]);
                lower.push_back(sys.lower[i]);
                upper.push_back(sys.upper[i]);
                payoff.push_back(g[i]);
            }
        }
    };

    // Relaxes and projects nodes [begin, end) of one colour. The neighbours of node j are
    // other[j - shift] and other[j + 1 - shift]. Returns the largest change.
    static double relax(Half& h, const double* other, std::size_t shift, std::size_t begin,
                        std::size_t end, double omega) {
        using namespace simd;
        constexpr std::size_t W = kWidth;
        std::size_t j = begin;
        const Vec om = set1(omega);
        Vec change = set1(0.0);
        for (; j + W <= end; j += W) {
            const Vec old = load(&h.V[j]);
            const Vec gauss_seidel = fmadd(load(&h.lower[j]), load(other + (j - shift)),
                                           fmadd(load(&h.upper[j]), load(other + (j + 1 - shift)), load(&h.rhs[j])));
            const Vec next = max(fmadd(om, gauss_seidel - old, old), load(&h.payoff[j]));
            change = max(change, abs(next - old));
            store(&h.V[j], next);
        }
        double lanes[W];
        store(lanes, change);
        double largest = *std::max_element(lanes, lanes + W);
        for (; j < end; ++j) {
            const double gauss_seidel = h.rhs[j] + h.lower[j] * other[j - shift] + h.upper[j] * other[j + 1 - shift];
            const double next = std::max(h.V[j] + omega * (gauss_seidel - h.V[j]), h.payoff[j]);
            largest = std::max(largest, std::fabs(next - h.V[j]));
            h.V[j] = next;
        }
        return largest;
    }

    // Thomas algorithm: without the exercise constraint the system is linear and needs no iteration.
    static void solve_tridiagonal(const System& sys, std::vector<double>& V) {
        const std::size_t N = V.size() - 1;
        std::vector<double> ratio(N + 1, 0.0);
        for (std::size_t i = 1; i < N; ++i) {
            const double pivot = 1.0 / (1.0 - sys.lower[i] * ratio[i - 1]);
            ratio[i] = sys.upper[i] * pivot;
            V[i] = (sys.rhs[i] + sys.lower[i] * V[i - 1]) * pivot;
        }
        for (std::size_t i = N - 1; i >= 1; --i) V[i] += ratio[i] * V[i + 1];
    }

    // Quadratic through the three nodes nearest S0, differentiated for delta and gamma.
    static Local interpolate(const Grid& g, const std::vector<double>& V, double S0) {
        const std::size_t last = g.S.size() - 1;
        std::size_t i = static_cast<std::size_t>(std::lower_bound(g.S.begin(), g.S.end(), S0) - g.S.begin());
        if (i > 0 && S0 - g.S[i - 1] < g.S[i] - S0) --i;
        i = std::clamp(i, std::size_t{1}, last - 1);
        const double left = (V[i] - V[i - 1]) / (g.S[i] - g.S[i - 1]);
        const double right = (V[i + 1] - V[i]) / (g.S[i + 1] - g.S[i]);
        const double half_gamma = (right - left) / (g.S[i + 1] - g.S[i - 1]);
        const double a = S0 - g.S[i - 1], b = S0 - g.S[i];
        return {V[i - 1] + a * left + a * b * half_gamma, left + (a + b) * half_gamma, 2.0 * half_gamma};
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

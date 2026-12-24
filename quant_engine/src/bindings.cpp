#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "aad_pricer.hpp"
#include "analytical_pricer.hpp"
#include "calibration.hpp"
#include "pde_solver.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;
using namespace py::literals;
using namespace quant;

// c_style + noconvert: the array must already be contiguous and of exactly this dtype.
// pybind11 would otherwise make a converted copy without telling the caller.
using DoubleColumn = py::array_t<double, py::array::c_style>;
using FlagColumn = py::array_t<std::int8_t, py::array::c_style>;

static const char* const kGreekNames[] = {"delta", "gamma", "vega", "theta", "rho"};

/**
 * The C++ kernel reads the NumPy input buffers and writes the NumPy output buffers in place.
 * Nothing is copied in either direction. Pass `out` to reuse output arrays between calls.
 */
static py::dict price_european_batch(const DoubleColumn& S, const DoubleColumn& K, const DoubleColumn& T,
                                     const FlagColumn& is_call, const YieldCurve& discount_curve,
                                     const YieldCurve& dividend_curve, const VolatilitySurface& vol_surface,
                                     bool greeks, bool parallel, const py::object& out) {
    const py::ssize_t n = S.size();
    if (S.ndim() != 1 || K.ndim() != 1 || T.ndim() != 1 || is_call.ndim() != 1 || K.size() != n ||
        T.size() != n || is_call.size() != n)
        throw std::invalid_argument("S, K, T and is_call must be one-dimensional and of equal length.");

    std::vector<std::string> names{"price"};
    if (greeks) names.insert(names.end(), std::begin(kGreekNames), std::end(kGreekNames));

    py::dict result;
    std::vector<double*> columns;
    for (const std::string& name : names) {
        DoubleColumn column;
        if (out.is_none()) {
            column = DoubleColumn(n);
        } else {
            const py::object supplied = out[py::str(name)];
            if (!py::isinstance<DoubleColumn>(supplied))
                throw py::type_error("out['" + name + "'] must be a contiguous float64 array.");
            column = py::reinterpret_borrow<DoubleColumn>(supplied);
            if (column.ndim() != 1 || column.size() != n)
                throw std::invalid_argument("out['" + name + "'] has the wrong shape.");
        }
        double* data = column.mutable_data();  // throws if the array is read-only
        const auto overlaps = [&](const void* p, std::size_t bytes) {
            const auto a = reinterpret_cast<std::uintptr_t>(data), b = reinterpret_cast<std::uintptr_t>(p);
            return n > 0 && a < b + bytes && b < a + static_cast<std::size_t>(n) * sizeof(double);
        };
        const std::size_t bytes = static_cast<std::size_t>(n) * sizeof(double);
        const bool clash = overlaps(S.data(), bytes) || overlaps(K.data(), bytes) || overlaps(T.data(), bytes) ||
                           overlaps(is_call.data(), static_cast<std::size_t>(n)) ||
                           std::any_of(columns.begin(), columns.end(), [&](double* c) { return overlaps(c, bytes); });
        if (clash) throw std::invalid_argument("out['" + name + "'] overlaps another array.");
        columns.push_back(data);
        result[py::str(name)] = column;
    }

    const EuropeanInputs in{S.data(), K.data(), T.data(), is_call.data(), static_cast<std::size_t>(n)};
    EuropeanOutputs to{columns[0]};
    if (greeks) to = {columns[0], columns[1], columns[2], columns[3], columns[4], columns[5]};
    {
        py::gil_scoped_release release;  // other Python threads may run while C++ works
        AnalyticalPricer::price_batch(in, discount_curve, dividend_curve, vol_surface, to, parallel);
    }
    return result;
}

static OptionType option_type(bool is_call) { return is_call ? OptionType::Call : OptionType::Put; }

static PdeSettings pde_settings(int space_steps, int time_steps, double omega) {
    PdeSettings s;
    s.space_steps = space_steps;
    s.time_steps = time_steps;
    s.omega = omega;
    return s;
}

PYBIND11_MODULE(pyquant_engine, m) {
    m.doc() = "Options pricing: SIMD Black-Scholes batches, AAD Greeks, American options by PDE";
    m.attr("simd_backend") = simd::kIsaName;
#ifdef _OPENMP
    m.attr("has_openmp") = true;
#else
    m.attr("has_openmp") = false;
#endif

    py::class_<YieldCurve>(m, "YieldCurve")
        .def(py::init<const std::vector<double>&, const std::vector<double>&>(), "tenors"_a, "zero_rates"_a)
        .def_static("flat", &YieldCurve::flat, "rate"_a)
        .def_property_readonly("tenors", &YieldCurve::tenors)
        .def_property_readonly("zero_rates", &YieldCurve::zero_rates)
        .def("get_rate", &YieldCurve::get_rate, "T"_a)
        .def("get_discount_factor", &YieldCurve::get_discount_factor, "T"_a)
        .def("get_forward_rate", &YieldCurve::get_forward_rate, "t1"_a, "t2"_a);

    py::class_<ArbitrageReport>(m, "ArbitrageReport")
        .def_readonly("calendar_violations", &ArbitrageReport::calendar_violations)
        .def_readonly("butterfly_violations", &ArbitrageReport::butterfly_violations)
        .def_property_readonly("clean", &ArbitrageReport::clean);

    py::class_<VolatilitySurface>(m, "VolatilitySurface")
        .def(py::init<const std::vector<double>&, const std::vector<double>&, const std::vector<std::vector<double>>&>(),
             "tenors"_a, "strikes"_a, "vol_matrix"_a)
        .def_static("flat", &VolatilitySurface::flat, "vol"_a)
        .def("get_volatility", &VolatilitySurface::get_volatility, "T"_a, "K"_a)
        .def("check_arbitrage", &VolatilitySurface::check_arbitrage, "spot"_a, "discount_curve"_a, "dividend_curve"_a);

    m.def("price_european_batch", &price_european_batch, "S"_a.noconvert(), "K"_a.noconvert(), "T"_a.noconvert(),
          "is_call"_a.noconvert(), "discount_curve"_a, "dividend_curve"_a, "vol_surface"_a, "greeks"_a = true,
          "parallel"_a = false, "out"_a = py::none(),
          "Zero-copy batch pricing. Inputs: contiguous float64 columns, and int8 is_call (1 call, 0 put).");

    py::class_<AadGreeks>(m, "AadGreeks")
        .def_readonly("price", &AadGreeks::price)
        .def_readonly("delta", &AadGreeks::delta)
        .def_readonly("dual_delta", &AadGreeks::dual_delta)
        .def_readonly("theta", &AadGreeks::theta)
        .def_readonly("rho", &AadGreeks::rho)
        .def_readonly("dividend_rho", &AadGreeks::dividend_rho)
        .def_readonly("vega", &AadGreeks::vega)
        .def_readonly("gamma", &AadGreeks::gamma)
        .def_readonly("charm", &AadGreeks::charm)
        .def_readonly("vanna", &AadGreeks::vanna);
    m.def("aad_greeks", [](double S, double K, double T, double r, double q, double sigma, bool is_call) {
              return aad_greeks(S, K, T, r, q, sigma, option_type(is_call));
          }, "S"_a, "K"_a, "T"_a, "r"_a, "q"_a, "sigma"_a, "is_call"_a);

    py::class_<MarketRisk>(m, "MarketRisk")
        .def_readonly("price", &MarketRisk::price)
        .def_readonly("delta", &MarketRisk::delta)
        .def_readonly("discount_nodes", &MarketRisk::discount_nodes)
        .def_readonly("dividend_nodes", &MarketRisk::dividend_nodes)
        .def_readonly("vol_nodes", &MarketRisk::vol_nodes);
    m.def("aad_market_risk", [](double S, double K, double T, bool is_call, const YieldCurve& r, const YieldCurve& q,
                                const VolatilitySurface& v) { return aad_market_risk(S, K, T, option_type(is_call), r, q, v); },
          "S"_a, "K"_a, "T"_a, "is_call"_a, "discount_curve"_a, "dividend_curve"_a, "vol_surface"_a);

    py::class_<AmericanResult>(m, "AmericanResult")
        .def_readonly("price", &AmericanResult::price)
        .def_readonly("early_exercise_premium", &AmericanResult::early_exercise_premium)
        .def_readonly("american_grid", &AmericanResult::american_grid)
        .def_readonly("european_grid", &AmericanResult::european_grid)
        .def_readonly("european_closed_form", &AmericanResult::european_closed_form)
        .def_readonly("delta", &AmericanResult::delta)
        .def_readonly("gamma", &AmericanResult::gamma)
        .def_readonly("exercise_boundary", &AmericanResult::exercise_boundary)
        .def_readonly("average_iterations", &AmericanResult::average_iterations);
    m.def("price_american", [](double S0, double K, double T, double r, double q, double sigma, bool is_call,
                               int space_steps, int time_steps, double omega) {
              return AmericanPDESolver::solve(S0, K, T, r, q, sigma, option_type(is_call), pde_settings(space_steps, time_steps, omega));
          }, "S0"_a, "K"_a, "T"_a, "r"_a, "q"_a, "sigma"_a, "is_call"_a, "space_steps"_a = 200, "time_steps"_a = 100,
          "omega"_a = 0.0, "Crank-Nicolson + PSOR with constant parameters. omega = 0 chooses it automatically.");
    m.def("price_american_with_curves", [](double S0, double K, double T, bool is_call, const YieldCurve& r, const YieldCurve& q,
                                           const VolatilitySurface& v, int space_steps, int time_steps, double omega) {
              return AmericanPDESolver::solve(S0, K, T, option_type(is_call), r, q, v, pde_settings(space_steps, time_steps, omega));
          }, "S0"_a, "K"_a, "T"_a, "is_call"_a, "discount_curve"_a, "dividend_curve"_a, "vol_surface"_a,
          "space_steps"_a = 200, "time_steps"_a = 100, "omega"_a = 0.0,
          "As price_american, with forward rates taken from the curves at every time step.");

    m.def("bootstrap_par_curve", &bootstrap_par_curve, "maturities"_a, "par_yields"_a,
          "Zero curve from US Treasury par yields (simple up to 6 months, semiannual bond beyond).");
    m.def("coupon_bond_price", &coupon_bond_price, "curve"_a, "maturity"_a, "coupon"_a);
    m.def("implied_volatility", [](double price, double S, double K, double T, double r, double q, bool is_call) {
              return implied_volatility(price, S, K, T, r, q, option_type(is_call));
          }, "price"_a, "S"_a, "K"_a, "T"_a, "r"_a, "q"_a, "is_call"_a);
    // Vectorised over quotes that share spot and rates, since each needs several PDE solves.
    m.def("american_implied_volatilities", [](const DoubleColumn& price, double S, const DoubleColumn& K, double T, double r,
                                              double q, const FlagColumn& is_call, int space_steps, int time_steps) {
              const py::ssize_t n = price.size();
              if (price.ndim() != 1 || K.ndim() != 1 || is_call.ndim() != 1 || K.size() != n || is_call.size() != n)
                  throw std::invalid_argument("price, K and is_call must be one-dimensional and of equal length.");
              DoubleColumn vols(n);
              const double *p = price.data(), *k = K.data();
              const std::int8_t* c = is_call.data();
              double* v = vols.mutable_data();
              const PdeSettings settings = pde_settings(space_steps, time_steps, 0.0);
              {
                  py::gil_scoped_release release;
                  for (py::ssize_t i = 0; i < n; ++i)
                      v[i] = american_implied_volatility(p[i], S, k[i], T, r, q, option_type(c[i]), settings);
              }
              return vols;
          }, "price"_a.noconvert(), "S"_a, "K"_a.noconvert(), "T"_a, "r"_a, "q"_a, "is_call"_a.noconvert(),
          "space_steps"_a = 200, "time_steps"_a = 100);
}

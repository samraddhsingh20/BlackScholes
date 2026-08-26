#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h> // Enables automatic conversion of Python lists to std::vector
#include "contracts.hpp"
#include "yield_curve.hpp"
#include "volatility_surface.hpp"
#include "analytical_pricer.hpp"
#include "pde_solver.hpp"

namespace py = pybind11;

/**
 * Zero-copy pricing interface accepting 1D NumPy arrays and C++ Market Data Objects
 */
py::dict price_batch_numpy(
    py::array_t<double> S,
    py::array_t<double> K,
    py::array_t<double> T,
    py::array_t<int8_t> is_call,
    const quant::YieldCurve& discount_curve,
    const quant::YieldCurve& dividend_curve,
    const quant::VolatilitySurface& vol_surface)
{
    py::buffer_info buf_S = S.request();
    std::size_t n = buf_S.size;

    // Pre-allocate the Structure of Arrays (SoA)
    quant::SoA_EuropeanBatch batch(n);
    std::memcpy(batch.S.data(),       S.data(),       n * sizeof(double));
    std::memcpy(batch.K.data(),       K.data(),       n * sizeof(double));
    std::memcpy(batch.T.data(),       T.data(),       n * sizeof(double));
    std::memcpy(batch.is_call.data(), is_call.data(), n * sizeof(int8_t));

    // Execute SIMD Analytical Engine with Term Structures
    quant::AnalyticalPricer::price_batch(batch, discount_curve, dividend_curve, vol_surface);

    // Create output NumPy arrays and copy the results
    py::array_t<double> out_price(n), out_delta(n), out_gamma(n), out_vega(n);
    std::memcpy(out_price.mutable_data(), batch.price.data(), n * sizeof(double));
    std::memcpy(out_delta.mutable_data(), batch.delta.data(), n * sizeof(double));
    std::memcpy(out_gamma.mutable_data(), batch.gamma.data(), n * sizeof(double));
    std::memcpy(out_vega.mutable_data(),  batch.vega.data(),  n * sizeof(double));

    py::dict result;
    result["price"] = out_price;
    result["delta"] = out_delta;
    result["gamma"] = out_gamma;
    result["vega"]  = out_vega;
    return result;
}

PYBIND11_MODULE(pyquant_engine, m) {
    m.doc() = "Institutional C++20 Options Pricing Library with NumPy Interoperability";
    
    // Bind the YieldCurve class to Python
    py::class_<quant::YieldCurve>(m, "YieldCurve")
        .def(py::init<const std::vector<double>&, const std::vector<double>&>(),
             py::arg("tenors"), py::arg("zero_rates"))
        .def("get_rate", &quant::YieldCurve::get_rate);

    // Bind the VolatilitySurface class to Python
    py::class_<quant::VolatilitySurface>(m, "VolatilitySurface")
        .def(py::init<const std::vector<double>&, const std::vector<double>&, const std::vector<std::vector<double>>&>(),
             py::arg("tenors"), py::arg("strikes"), py::arg("vol_matrix"))
        .def("get_volatility", &quant::VolatilitySurface::get_volatility);

    // Bind the European Batch Pricer
    m.def("price_european_batch", &price_batch_numpy, "Vectorized SoA European pricing engine");

    // Bind the American PDE Solver
    m.def("price_american", &quant::AmericanPDESolver::price_american_option, 
          "Crank-Nicolson + PSOR free-boundary American pricing",
          py::arg("S0"), py::arg("K"), py::arg("T"), py::arg("r"), 
          py::arg("q"), py::arg("sigma"), py::arg("type"),
          py::arg("N_S") = 200, py::arg("N_T") = 200, py::arg("omega") = 1.35);
}
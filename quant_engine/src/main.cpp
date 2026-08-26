#include <iostream>
#include <iomanip>
#include "aad_tape.hpp"

int main() {
    std::cout << "========================================================\n";
    std::cout << "       INSTITUTIONAL AAD RISK TAPE DEMONSTRATION        \n";
    std::cout << "========================================================\n\n";

    // 1. Clear the tape for a fresh calculation
    quant::global_tape.rewind();

    // 2. Define our Market Inputs as "Active Variables" (adouble)
    quant::adouble S = 100.0;     // Spot Price
    quant::adouble K = 100.0;     // Strike Price
    quant::adouble sigma = 0.20;  // Volatility

    // 3. Perform a mathematical operation (e.g., an arbitrary custom payoff)
    // Formula: Price = max(S - K, 0) * exp(sigma)
    quant::adouble intrinsic = quant::max(S - K, quant::adouble(0.0));
    quant::adouble price = intrinsic * quant::exp(sigma);

    // 4. The Magic: Propagate the derivatives backward through the graph!
    quant::global_tape.propagate_backward(price.index());

    // 5. Extract Exact Greeks (Derivatives) instantly without bumping
    std::cout << "Calculated Price : " << price.val() << "\n\n";
    std::cout << "Exact Delta (dP/dS) : " << S.adjoint() << "\n";
    std::cout << "Exact Vega  (dP/dVol) : " << sigma.adjoint() << "\n";
    std::cout << "Strike Sens (dP/dK) : " << K.adjoint() << "\n";

    return 0;
}
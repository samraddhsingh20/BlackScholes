#ifndef QUANT_ENGINE_AAD_TAPE_HPP
#define QUANT_ENGINE_AAD_TAPE_HPP

#include <vector>
#include <cmath>
#include <algorithm>

namespace quant {

// 1. The Computational Graph Node
struct AADNode {
    double adjoint{0.0};  // The accumulated derivative
    double d_left{0.0};   // Partial derivative with respect to left operand
    double d_right{0.0};  // Partial derivative with respect to right operand
    int left{-1};         // Tape index of the left operand
    int right{-1};        // Tape index of the right operand
};

// 2. The Computational Tape
class AADTape {
public:
    std::vector<double> values;
    std::vector<AADNode> nodes;

    AADTape() { reserve(1000000); } // Pre-allocate memory for deep PDE unrolling
    
    void reserve(std::size_t n) { 
        values.reserve(n); 
        nodes.reserve(n); 
    }
    
    void rewind() { 
        values.clear(); 
        nodes.clear(); 
    }

    // Records a mathematical operation to the tape
    int record(double v, int l = -1, int r = -1, double dl = 0.0, double dr = 0.0) {
        int idx = static_cast<int>(values.size());
        values.push_back(v);
        nodes.push_back({0.0, dl, dr, l, r});
        return idx;
    }

    // The Reverse Mode / Backpropagation Step
    void propagate_backward(int root_idx) {
        nodes[root_idx].adjoint = 1.0; // Seed the root derivative (dPrice/dPrice = 1)
        
        // Traverse the graph backwards to apply the chain rule
        for (int i = root_idx; i >= 0; --i) {
            double adj = nodes[i].adjoint;
            if (adj != 0.0) {
                int l = nodes[i].left;
                int r = nodes[i].right;
                if (l != -1) nodes[l].adjoint += adj * nodes[i].d_left;
                if (r != -1) nodes[r].adjoint += adj * nodes[i].d_right;
            }
        }
    }
};

// Thread-local tape ensures thread safety if used with OpenMP task scheduling
inline thread_local AADTape global_tape;

// 3. The Active Variable (Operator Overloading)
class adouble {
public:
    int idx_;
    adouble(int i, bool /*internal_flag*/) : idx_(i) {} // Internal constructor
    
public:
    adouble() : idx_(-1) {}
    adouble(double v) : idx_(global_tape.record(v)) {} // Record constant or input

    double val() const { return global_tape.values[idx_]; }
    double adjoint() const { return global_tape.nodes[idx_].adjoint; }
    int index() const { return idx_; }

    // Math Overloads: Generates the computational graph in real-time
    adouble operator+(const adouble& rhs) const {
        return adouble(global_tape.record(val() + rhs.val(), idx_, rhs.idx_, 1.0, 1.0), true);
    }
    
    adouble operator-(const adouble& rhs) const {
        return adouble(global_tape.record(val() - rhs.val(), idx_, rhs.idx_, 1.0, -1.0), true);
    }
    
    adouble operator*(const adouble& rhs) const {
        // Product Rule: d(u*v)/du = v, d(u*v)/dv = u
        return adouble(global_tape.record(val() * rhs.val(), idx_, rhs.idx_, rhs.val(), val()), true);
    }
    
    adouble operator/(const adouble& rhs) const {
        // Quotient Rule
        double v2 = rhs.val();
        return adouble(global_tape.record(val() / v2, idx_, rhs.idx_, 1.0 / v2, -val() / (v2 * v2)), true);
    }
};

// Specialized Math Functions for Option Pricing
inline adouble exp(const adouble& x) {
    double v = std::exp(x.val());
    return {global_tape.record(v, x.index(), -1, v, 0.0), true}; // d(e^x)/dx = e^x
}

inline adouble max(const adouble& x, const adouble& y) {
    bool x_max = x.val() > y.val();
    double v = x_max ? x.val() : y.val();
    // Derivative is 1.0 for whichever branch was taken, 0.0 for the other
    return {global_tape.record(v, x.index(), y.index(), x_max ? 1.0 : 0.0, x_max ? 0.0 : 1.0), true};
}

} // namespace quant

#endif // QUANT_ENGINE_AAD_TAPE_HPP
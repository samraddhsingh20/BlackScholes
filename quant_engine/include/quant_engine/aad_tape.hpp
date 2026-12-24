#ifndef QUANT_ENGINE_AAD_TAPE_HPP
#define QUANT_ENGINE_AAD_TAPE_HPP

#include "math_utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

// Reverse-mode automatic differentiation by operator overloading.
//
// Running a formula on Var<V> evaluates it and records every operation on a tape. One
// backward sweep of the tape then gives the derivative of the result with respect to every
// input, at a cost that does not grow with the number of inputs.
//
//   V = double : first derivatives.
//   V = Dual   : forward-over-reverse. The sweep itself is differentiated along one chosen
//                direction, which adds one full row of the Hessian (e.g. gamma and vanna).

namespace quant::aad {

// ---------------------------------------------------------------------------
// Forward mode: a value and its derivative along one direction
// ---------------------------------------------------------------------------
struct Dual {
    double v{0.0};
    double d{0.0};
    Dual() = default;
    Dual(double value, double tangent = 0.0) : v(value), d(tangent) {}
};

inline Dual operator+(Dual a, Dual b) { return {a.v + b.v, a.d + b.d}; }
inline Dual operator-(Dual a, Dual b) { return {a.v - b.v, a.d - b.d}; }
inline Dual operator-(Dual a) { return {-a.v, -a.d}; }
inline Dual operator*(Dual a, Dual b) { return {a.v * b.v, a.d * b.v + a.v * b.d}; }
inline Dual operator/(Dual a, Dual b) {
    const double ratio = a.v / b.v;
    return {ratio, (a.d - ratio * b.d) / b.v};
}
inline Dual exp(Dual a) { const double e = std::exp(a.v); return {e, e * a.d}; }
inline Dual log(Dual a) { return {std::log(a.v), a.d / a.v}; }
inline Dual sqrt(Dual a) { const double s = std::sqrt(a.v); return {s, 0.5 * a.d / s}; }
inline Dual norm_pdf(Dual a) { const double p = math::norm_pdf(a.v); return {p, -a.v * p * a.d}; }
inline Dual norm_cdf(Dual a) { return {math::norm_cdf(a.v), math::norm_pdf(a.v) * a.d}; }

inline double value_of(double x) { return x; }
inline double value_of(Dual x) { return x.v; }

// ---------------------------------------------------------------------------
// The tape
// ---------------------------------------------------------------------------
template <class V>
class Tape {
public:
    struct Node {
        int left, right;      // tape positions of the operands, -1 if absent or constant
        V d_left, d_right;    // local partial derivatives, fixed during the forward pass
        V adjoint;            // d(result)/d(this node), filled in by the backward sweep
    };

    // One tape per thread: threads never share nodes, so no locking is needed.
    static Tape& active() {
        static thread_local Tape tape;
        return tape;
    }

    void clear() noexcept { nodes_.clear(); }  // keeps capacity, so reuse does not allocate
    std::size_t size() const noexcept { return nodes_.size(); }

    int record(int left = -1, V d_left = V(0.0), int right = -1, V d_right = V(0.0)) {
        nodes_.push_back({left, right, d_left, d_right, V(0.0)});
        return static_cast<int>(nodes_.size()) - 1;
    }

    // Operands always precede results on the tape, so a reverse walk visits each node only
    // after every use of it has already contributed to its adjoint.
    void propagate(int result) {
        for (Node& n : nodes_) n.adjoint = V(0.0);
        if (result < 0) return;  // the result is a constant
        nodes_[static_cast<std::size_t>(result)].adjoint = V(1.0);
        for (int i = result; i >= 0; --i) {
            const Node n = nodes_[static_cast<std::size_t>(i)];
            if (n.left >= 0) accumulate(n.left, n.adjoint * n.d_left);
            if (n.right >= 0) accumulate(n.right, n.adjoint * n.d_right);
        }
    }

    V adjoint(int i) const { return i < 0 ? V(0.0) : nodes_[static_cast<std::size_t>(i)].adjoint; }

private:
    void accumulate(int i, V amount) {
        V& a = nodes_[static_cast<std::size_t>(i)].adjoint;
        a = a + amount;
    }
    std::vector<Node> nodes_;
};

// ---------------------------------------------------------------------------
// The active variable
// ---------------------------------------------------------------------------
template <class V>
class Var {
public:
    Var() = default;
    Var(double constant) : value_(constant) {}  // constants are not recorded
    Var(V value, int index) : value_(value), index_(index) {}

    static Var input(V value) { return {value, Tape<V>::active().record()}; }

    V value() const { return value_; }
    int index() const { return index_; }
    V adjoint() const { return Tape<V>::active().adjoint(index_); }

    friend Var operator+(const Var& a, const Var& b) {
        return binary(a.value_ + b.value_, a, V(1.0), b, V(1.0));
    }
    friend Var operator-(const Var& a, const Var& b) {
        return binary(a.value_ - b.value_, a, V(1.0), b, V(-1.0));
    }
    friend Var operator*(const Var& a, const Var& b) {
        return binary(a.value_ * b.value_, a, b.value_, b, a.value_);
    }
    friend Var operator/(const Var& a, const Var& b) {
        const V ratio = a.value_ / b.value_;
        return binary(ratio, a, V(1.0) / b.value_, b, -ratio / b.value_);
    }
    friend Var operator-(const Var& a) { return unary(-a.value_, a, V(-1.0)); }

    friend Var exp(const Var& a) {
        using std::exp;
        const V e = exp(a.value_);
        return unary(e, a, e);
    }
    friend Var log(const Var& a) {
        using std::log;
        return unary(log(a.value_), a, V(1.0) / a.value_);
    }
    friend Var sqrt(const Var& a) {
        using std::sqrt;
        const V s = sqrt(a.value_);
        return unary(s, a, V(0.5) / s);
    }
    friend Var norm_cdf(const Var& a) {
        using math::norm_cdf;
        using math::norm_pdf;
        return unary(norm_cdf(a.value_), a, norm_pdf(a.value_));
    }
    // Not differentiable at a == b. There this returns b's derivative (a one-sided choice).
    friend Var max(const Var& a, const Var& b) {
        return value_of(a.value_) > value_of(b.value_) ? a : b;
    }

private:
    static Var unary(V value, const Var& a, V da) {
        if (a.index_ < 0) return {value, -1};
        return {value, Tape<V>::active().record(a.index_, da)};
    }
    static Var binary(V value, const Var& a, V da, const Var& b, V db) {
        if (a.index_ < 0 && b.index_ < 0) return {value, -1};
        return {value, Tape<V>::active().record(a.index_, da, b.index_, db)};
    }

    V value_{0.0};
    int index_{-1};
};

}  // namespace quant::aad

#endif  // QUANT_ENGINE_AAD_TAPE_HPP

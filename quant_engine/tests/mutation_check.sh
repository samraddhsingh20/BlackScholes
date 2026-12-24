#!/usr/bin/env bash
# Injects four bugs, one at a time, into a temporary copy and checks that test_engine fails.
set -euo pipefail
source_dir=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
flags=(-std=c++20 -O2 -Wno-unknown-pragmas)
case $(uname -m) in x86_64) flags+=(-mavx2 -mfma) ;; esac

mutate() {  # description, file, sed expression
    rm -rf "$work/src"; mkdir "$work/src"
    cp -r "$source_dir/include" "$source_dir/tests" "$work/src"
    local file="$work/src/include/quant_engine/$2"
    sed "$3" "$file" > "$work/new"
    if cmp -s "$file" "$work/new"; then echo "NOT APPLIED: $1"; exit 1; fi
    cp "$work/new" "$file"
    "${CXX:-c++}" "${flags[@]}" -I"$work/src/include/quant_engine" "$work/src/tests/test_engine.cpp" -o "$work/t"
    if "$work/t" > "$work/log"; then echo "MISSED: $1"; exit 1; fi
    echo "caught: $1 ($(tail -1 "$work/log"))"
}
mutate "wrong theta sign" analytical_pricer.hpp 's/r \* K_leg - q/r * K_leg + q/'
mutate "no early-exercise projection" pde_solver.hpp 's/old, old), load(&h.payoff\[j\])/old, old), set1(-1e300)/'
mutate "wrong sqrt derivative on the tape" aad_tape.hpp 's|V(0.5) / s|V(0.4) / s|'
mutate "wrong interval search" market_snapshot.hpp 's/(x >= nodes_\[i\])/(x >= nodes_[i] + 0.01)/'

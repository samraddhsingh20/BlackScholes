import numpy as np
import pytest
from scipy.stats import norm

import pyquant_engine as pe

RATES = pe.YieldCurve([0.25, 1.0, 5.0], [0.03, 0.035, 0.04])
DIVIDENDS = pe.YieldCurve.flat(0.01)
SURFACE = pe.VolatilitySurface([0.25, 1.0, 3.0], [80, 100, 120],
                               [[0.28, 0.21, 0.20], [0.26, 0.21, 0.20], [0.24, 0.21, 0.205]])
NAMES = ["price", "delta", "gamma", "vega", "theta", "rho"]


def book(n=10_007, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.uniform(70, 130, n), rng.uniform(70, 130, n), rng.uniform(0.05, 4, n),
            rng.integers(0, 2, n, dtype=np.int8))


def test_prices_match_scipy():
    S, K, T, is_call = book()
    r = np.array([RATES.get_rate(t) for t in T])
    q = np.array([DIVIDENDS.get_rate(t) for t in T])
    vol = np.array([SURFACE.get_volatility(t, k) for t, k in zip(T, K)])
    d1 = (np.log(S / K) + (r - q + vol**2 / 2) * T) / (vol * np.sqrt(T))
    d2 = d1 - vol * np.sqrt(T)
    w = np.where(is_call == 1, 1.0, -1.0)
    want = w * (S * np.exp(-q * T) * norm.cdf(w * d1) - K * np.exp(-r * T) * norm.cdf(w * d2))
    got = pe.price_european_batch(S, K, T, is_call, RATES, DIVIDENDS, SURFACE)
    np.testing.assert_allclose(got["price"], want, rtol=0, atol=1e-11)
    np.testing.assert_allclose(got["delta"], w * np.exp(-q * T) * norm.cdf(w * d1), rtol=0, atol=1e-13)


def test_results_are_written_into_the_callers_arrays():
    S, K, T, is_call = book()
    out = {name: np.zeros(S.size) for name in NAMES}
    address = {name: a.ctypes.data for name, a in out.items()}
    got = pe.price_european_batch(S, K, T, is_call, RATES, DIVIDENDS, SURFACE, out=out)
    for name in NAMES:
        assert got[name] is out[name]
        assert out[name].ctypes.data == address[name]
        assert np.any(out[name] != 0)


@pytest.mark.parametrize("bad", [
    lambda S: S.astype(np.float32),        # wrong dtype would need a conversion copy
    lambda S: np.repeat(S, 2)[::2],        # strided memory would need a packing copy
    lambda S: S.tolist(),
])
def test_inputs_that_would_need_a_copy_are_rejected(bad):
    S, K, T, is_call = book(100)
    with pytest.raises(TypeError):
        pe.price_european_batch(bad(S), K, T, is_call, RATES, DIVIDENDS, SURFACE)


def test_shape_overlap_and_read_only_errors():
    S, K, T, is_call = book(100)
    with pytest.raises(ValueError):
        pe.price_european_batch(S, K[:-1], T, is_call, RATES, DIVIDENDS, SURFACE)
    with pytest.raises(ValueError):
        pe.price_european_batch(S, K, T, is_call, RATES, DIVIDENDS, SURFACE, greeks=False, out={"price": S})
    frozen = np.zeros(100)
    frozen.flags.writeable = False
    with pytest.raises(ValueError):
        pe.price_european_batch(S, K, T, is_call, RATES, DIVIDENDS, SURFACE, greeks=False, out={"price": frozen})


def test_parallel_and_empty_batches():
    S, K, T, is_call = book()
    serial = pe.price_european_batch(S, K, T, is_call, RATES, DIVIDENDS, SURFACE)
    threaded = pe.price_european_batch(S, K, T, is_call, RATES, DIVIDENDS, SURFACE, parallel=True)
    for name in NAMES:
        np.testing.assert_array_equal(serial[name], threaded[name])
    empty = np.empty(0)
    assert pe.price_european_batch(empty, empty, empty, np.empty(0, np.int8), RATES, DIVIDENDS, SURFACE)["price"].size == 0


def test_aad_and_american_are_callable():
    g = pe.aad_greeks(100, 100, 1, 0.05, 0, 0.2, True)
    assert g.price == pytest.approx(10.450583572185565, abs=1e-12)
    assert g.gamma == pytest.approx(0.018762017345846895, abs=1e-14)
    a = pe.price_american(100, 100, 1, 0.05, 0, 0.2, is_call=False)
    assert a.price == pytest.approx(6.0904, abs=1e-3)
    assert a.price == pytest.approx(a.european_closed_form + a.early_exercise_premium)
    curves = pe.price_american_with_curves(100, 100, 1, False, RATES, DIVIDENDS, SURFACE)
    assert curves.early_exercise_premium > 0
    risk = pe.aad_market_risk(100, 95, 0.5, True, RATES, DIVIDENDS, SURFACE)
    assert len(risk.vol_nodes) == 9 and sum(risk.vol_nodes) > 0


def test_bad_market_data_raises():
    with pytest.raises(ValueError):
        pe.YieldCurve([2, 1], [0.01, 0.02])
    with pytest.raises(ValueError):
        pe.VolatilitySurface([1], [90, 100], [[0.2]])


def test_par_curve_reprices_its_bonds():
    maturities, yields = [0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0], [0.043, 0.044, 0.045, 0.046, 0.047, 0.049, 0.053]
    curve = pe.bootstrap_par_curve(maturities, yields)
    for T, y in zip(maturities, yields):
        if T <= 0.5:
            assert curve.get_discount_factor(T) == pytest.approx(1 / (1 + y * T), abs=1e-13)
        else:
            assert pe.coupon_bond_price(curve, T, y) == pytest.approx(1.0, abs=1e-12)


def test_implied_volatility_round_trip():
    K = np.array([80.0, 95.0, 105.0, 120.0])
    vol = np.array([0.30, 0.24, 0.21, 0.19])
    is_call = np.array([0, 0, 1, 1], dtype=np.int8)
    price = np.array([pe.price_american(100.0, k, 0.5, 0.045, 0.012, v, bool(c), space_steps=200, time_steps=100).price
                      for k, v, c in zip(K, vol, is_call)])
    got = pe.american_implied_volatilities(price, 100.0, K, 0.5, 0.045, 0.012, is_call)
    np.testing.assert_allclose(got, vol, atol=1e-5)
    unattainable = pe.american_implied_volatilities(np.array([150.0]), 100.0, K[:1], 0.5, 0.045, 0.012, is_call[:1])
    assert np.isnan(unattainable[0])


def test_american_price_never_exceeds_its_no_arbitrage_bound():
    assert pe.price_american(99.0, 100.0, 5.0, -0.02, 0.0, 5.0, True).price <= 99.0

"""Independent check against QuantLib, which shares no code with this engine."""
import numpy as np
import pytest

import pyquant_engine as pe

ql = pytest.importorskip("QuantLib")

TODAY = ql.Date(20, 11, 2026)
DAYS = ql.Actual365Fixed()


def handle(rate):
    if isinstance(rate, float):
        return ql.YieldTermStructureHandle(ql.FlatForward(TODAY, rate, DAYS))
    days, zeros = rate  # linear in the zero rate, flat before the first node, as in YieldCurve
    dates = [TODAY] + [TODAY + d for d in days]
    return ql.YieldTermStructureHandle(ql.ZeroCurve(dates, [zeros[0], *zeros], DAYS))


def option(S, K, days, r, q, vol, is_call, american):
    ql.Settings.instance().evaluationDate = TODAY
    process = ql.BlackScholesMertonProcess(
        ql.QuoteHandle(ql.SimpleQuote(S)), handle(q), handle(r),
        ql.BlackVolTermStructureHandle(ql.BlackConstantVol(TODAY, ql.NullCalendar(), vol, DAYS)))
    expiry = TODAY + days
    exercise = ql.AmericanExercise(TODAY, expiry) if american else ql.EuropeanExercise(expiry)
    return ql.VanillaOption(ql.PlainVanillaPayoff(ql.Option.Call if is_call else ql.Option.Put, K), exercise), process


def random_contracts(n, seed):
    rng = np.random.default_rng(seed)
    return [(100.0, float(rng.uniform(70, 130)), int(rng.integers(14, 1100)), float(rng.uniform(0.0, 0.08)),
             float(rng.uniform(0.0, 0.08)), float(rng.uniform(0.1, 0.6)), bool(rng.integers(2))) for _ in range(n)]


def test_european_price_and_greeks():
    worst = {}
    for S, K, days, r, q, vol, is_call in random_contracts(1000, 1):
        theirs, process = option(S, K, days, r, q, vol, is_call, american=False)
        theirs.setPricingEngine(ql.AnalyticEuropeanEngine(process))
        ours = pe.aad_greeks(S, K, days / 365, r, q, vol, is_call)
        pairs = {"price": theirs.NPV(), "delta": theirs.delta(), "gamma": theirs.gamma(), "vega": theirs.vega(),
                 "rho": theirs.rho(), "dividend_rho": theirs.dividendRho(), "dual_delta": theirs.strikeSensitivity(),
                 "theta": theirs.theta()}
        for name, value in pairs.items():
            worst[name] = max(worst.get(name, 0.0), abs(getattr(ours, name) - value))
    print("European, worst difference:", {k: f"{v:.1e}" for k, v in worst.items()})
    assert max(worst.values()) < 1e-9


def test_american_price_against_integral_equation_solver():
    """QdFp (Andersen, Lake and Offengenden) solves for the exercise boundary: no grid in common with a PDE."""
    errors = []
    for S, K, days, r, q, vol, is_call in random_contracts(300, 2):
        theirs, process = option(S, K, days, r, q, vol, is_call, american=True)
        theirs.setPricingEngine(ql.QdFpAmericanEngine(process, ql.QdFpAmericanEngine.highPrecisionScheme()))
        errors.append(pe.price_american(S, K, days / 365, r, q, vol, is_call).price - theirs.NPV())
    errors = np.array(errors)
    print(f"American, 300 contracts, spot 100: RMSE {np.sqrt((errors**2).mean()):.1e}, worst {np.abs(errors).max():.1e}")
    assert np.abs(errors).max() < 5e-3


@pytest.mark.parametrize("is_call", [False, True])
def test_american_price_with_sloped_curves(is_call):
    days = [91, 365, 1095]
    r, q = [0.02, 0.035, 0.05], [0.05, 0.03, 0.015]
    if is_call:
        r, q = q, r
    theirs, process = option(100.0, 100.0, 1095, (days, r), (days, q), 0.25, is_call, american=True)
    theirs.setPricingEngine(ql.FdBlackScholesVanillaEngine(process, 2000, 2000, 2))
    tenors = [d / 365 for d in days]
    ours = pe.price_american_with_curves(100.0, 100.0, 3.0, is_call, pe.YieldCurve(tenors, r), pe.YieldCurve(tenors, q),
                                         pe.VolatilitySurface.flat(0.25))
    print(f"Sloped curves, is_call={is_call}: ours {ours.price:.5f}, QuantLib {theirs.NPV():.5f}")
    assert ours.price == pytest.approx(theirs.NPV(), abs=3e-3)

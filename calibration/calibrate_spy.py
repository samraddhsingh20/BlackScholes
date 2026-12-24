"""Calibrate the yield curve, dividend curve and volatility surface to real market data.

    pip install numpy pandas scipy pybind11 ; build the module, then
    PYTHONPATH=build python calibration/calibrate_spy.py

Inputs, downloaded once into calibration/data (not committed) and checked by SHA-256:
  * SPY end-of-day option chains, November 2026. Marilux, marilux.dev, free sample.
    Its licence allows research and published work with credit, not redistribution of the file,
    so the repository stores only error statistics. The fitted market is written locally.
  * US Treasury daily par yields. US Treasury (public domain), via FACTANKER (CC0).

Method, for each trading day:
  1. Bootstrap zero rates from the par yields.
  2. For each expiry, find the dividend yield at which calls and puts near the money have the
     same American implied volatility. SPY options are American, so plain put-call parity
     does not hold and using it would bias the forward.
  3. Turn every remaining out-of-the-money mid quote into an American implied volatility.
  4. Fit the surface's node volatilities by weighted least squares, all expiries at once, subject
     to no calendar and no butterfly arbitrage. The surface and the constraints are both linear in
     the node values, so this is a convex problem with one answer.
  5. Score on quotes the fit never saw: every third strike, and separately whole expiries.
"""
import argparse
import hashlib
import json
import os
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyquant_engine as pe
from scipy.optimize import lsq_linear
from scipy.special import ndtr

HERE = Path(__file__).resolve().parent
HF = "https://huggingface.co/datasets"
SOURCES = {
    "SPY_options_eod_2026-11.csv": (
        f"{HF}/marilux-data/spy-options-eod-chains-sample/resolve/c4a5daa69a3a8fb8db4194c1df1eb5b7b2500c23/SPY_options_eod_2026-11.csv",
        "07b208b69435cf4f7c8d5a3a57e068e5bde279f7bbe54029c4d0b79bc018334c"),
    "treasury_par_yields.csv": (
        f"{HF}/factanker/factanker-us-treasury-yields/resolve/5d7f2fe6e2381ebab0c6031a60d6b8fb14a95ea1/data.csv",
        "214e1599cedff94d73bed7fb36077e7ec39bdc0cea5007eef9669f7f3331be45"),
}
TENOR_YEARS = {"1m": 1 / 12, "1_5m": 1.5 / 12, "2m": 2 / 12, "3m": 0.25, "4m": 4 / 12, "6m": 0.5, "1y": 1.0,
               "2y": 2.0, "3y": 3.0, "5y": 5.0, "7y": 7.0, "10y": 10.0, "20y": 20.0, "30y": 30.0}
STRIKE_NODES = np.array([0.60, 0.70, 0.76, 0.82, 0.87, 0.91, 0.94, 0.97, 1.00, 1.03, 1.06, 1.10, 1.16, 1.25])
MIN_DAYS, MAX_DAYS = 14, 800


def load(name):
    path = HERE / "data" / name
    url, digest = SOURCES[name]
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        partial = path.with_suffix(".part")
        urllib.request.urlretrieve(url, partial)
        partial.rename(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise RuntimeError(f"{path} does not match the expected checksum; delete it and retry.")
    return pd.read_csv(path)


def filter_quotes(chains):
    """Adds days to expiry and mid price, and keeps quotes that are liquid enough to use."""
    chains["days"] = (pd.to_datetime(chains.expiration) - pd.to_datetime(chains.date)).dt.days
    chains["mid"] = (chains.bid + chains.ask) / 2
    return chains[chains.days.between(MIN_DAYS, MAX_DAYS) & (chains.bid >= 0.05) & (chains.ask > chains.bid) &
                  ((chains.ask - chains.bid) / chains.mid < 0.25)]


def load_market():
    """Filtered SPY quotes and the par-yield table."""
    return filter_quotes(load("SPY_options_eod_2026-11.csv")), load("treasury_par_yields.csv")


def discount_curve(par_table, day):
    row = par_table[par_table.date <= day].iloc[-1]
    # The bond market closes on some days when stocks trade, such as Veterans Day (11 November).
    if (pd.Timestamp(day) - pd.Timestamp(row.date)).days > 4:
        raise RuntimeError(f"No recent Treasury yields for {day}")
    quotes = json.loads(row.tenors)
    tenors = [t for t in TENOR_YEARS if t in quotes]
    return pe.bootstrap_par_curve([TENOR_YEARS[t] for t in tenors], [quotes[t] / 100 for t in tenors]), row.date


def american_vols(mid, spot, strikes, T, r, q, is_call):
    return pe.american_implied_volatilities(np.ascontiguousarray(mid, float), spot, np.ascontiguousarray(strikes, float),
                                            T, r, q, np.ascontiguousarray(is_call, np.int8))


def implied_dividend_yield(chain, spot, T, r):
    """Yield q that equalises call and put American vols at the six strikes nearest the money."""
    pairs = chain.pivot(index="strike", columns="type", values="mid").dropna()
    pairs = pairs.loc[(pairs.index.to_series() - spot).abs().sort_values().index[:6]]
    if len(pairs) < 3:
        return np.nan
    K, ones = pairs.index.to_numpy(float), np.ones(len(pairs), np.int8)

    def gap(q):
        return np.nanmedian(american_vols(pairs.C, spot, K, T, r, q, ones) - american_vols(pairs.P, spot, K, T, r, q, 0 * ones))

    q0, q1 = 0.0, 0.012
    g0, g1 = gap(q0), gap(q1)
    for _ in range(12):  # secant; the gap is nearly linear in q
        if abs(g1) < 1e-7 or g1 == g0:
            break
        q0, g0, q1 = q1, g1, q1 - g1 * (q1 - q0) / (g1 - g0)
        g1 = gap(q1)
    return q1 if abs(g1) < 1e-5 else np.nan


def quotes_for_day(day_chain, spot, discount):
    """Out-of-the-money quotes with their American implied vols, plus the dividend yield per expiry."""
    kept, dividends = [], {}
    for days, chain in day_chain.groupby("days"):
        T = days / 365
        r = discount.get_rate(T)
        q = implied_dividend_yield(chain, spot, T, r)
        if not np.isfinite(q):
            continue
        forward = spot * np.exp((r - q) * T)
        sd = 0.25 * np.sqrt(T)
        moneyness = np.log(chain.strike / forward)
        otm = np.where(chain.type == "C", chain.strike >= forward, chain.strike < forward)
        x = chain[otm & moneyness.between(-3.5 * sd, 2.5 * sd) &
                  chain.strike.between(STRIKE_NODES[0] * spot, STRIKE_NODES[-1] * spot)].copy()
        x["T"], x["r"], x["q"] = T, r, q
        x["iv"] = american_vols(x.mid, spot, x.strike, T, r, q, x.type == "C")
        x = x.dropna(subset=["iv"])
        if len(x) >= 15:
            kept.append(x.sort_values("strike"))
            dividends[T] = q
    return pd.concat(kept, ignore_index=True), dividends


def hat_matrix(strikes, nodes):
    """Row i holds the linear-interpolation weights of strike i on the nodes."""
    return np.column_stack([np.interp(strikes, nodes, unit) for unit in np.eye(len(nodes))])


def least_squares_with_inequalities(A, b, G, h):
    """Minimise |A x - b| subject to G x >= h, by reduction to non-negative least squares.

    With A = QR and y = R x - Q'b the problem is the smallest |y| satisfying linear inequalities,
    whose dual is an NNLS problem (Lawson and Hanson, Solving Least Squares Problems, ch. 23).
    It is solved by SciPy's bounded least squares. SciPy 1.18's nnls gave a wrong answer without an
    error on 4 of the 190 days in clock_out_of_sample.py, so the answer is also checked for optimality.
    """
    Q, R = np.linalg.qr(A)
    centre = Q.T @ b
    M = np.linalg.solve(R.T, G.T).T
    length = np.linalg.norm(M, axis=1)
    M, rhs = M / length[:, None], (h - M @ centre) / length
    E = np.vstack([M.T, rhs])
    target = np.zeros(len(E))
    target[-1] = 1.0
    u = lsq_linear(E, target, (0, np.inf), method="bvls", tol=1e-14, max_iter=50 * E.shape[1]).x
    residual = E @ u - target
    if abs(residual[-1]) < 1e-12:
        raise RuntimeError("The arbitrage constraints are inconsistent.")
    multipliers = -u / residual[-1]
    y = M.T @ multipliers
    slack = M @ y - rhs
    # Optimal means feasible, with a zero multiplier (never negative) wherever there is slack.
    if slack.min() < -1e-10 or abs(multipliers @ slack) > 1e-8 * (y @ y):
        raise RuntimeError("The constrained fit did not converge.")
    return np.linalg.solve(R, y + centre)


def fit_surface(quotes, spot, arbitrage_free=True, smoothing=0.001):
    """Fit all node vols jointly. Every constraint below is linear in the node vols."""
    nodes, n = STRIKE_NODES * spot, len(STRIKE_NODES)
    tenors = sorted(quotes["T"].unique())
    size = n * len(tenors)
    # Curvature between neighbouring nodes. Penalised lightly, so a node with few quotes stays sensible.
    curvature = np.zeros((n - 2, n))
    for i in range(n - 2):
        a, b = STRIKE_NODES[i + 1] - STRIKE_NODES[i], STRIKE_NODES[i + 2] - STRIKE_NODES[i + 1]
        curvature[i, i:i + 3] = [1 / a, -1 / a - 1 / b, 1 / b]

    A, b, G, h = [], [], [], []

    def add(rows, values, block, left, right):
        wide = np.zeros((len(block), size))
        wide[:, rows * n:(rows + 1) * n] = block
        left.append(wide)
        right.append(values)

    forwards = []
    for i, T in enumerate(tenors):
        x = quotes[quotes["T"] == T]
        forwards.append(spot * np.exp((x.r.iloc[0] - x.q.iloc[0]) * T))
        H = hat_matrix(x.strike.to_numpy(float), nodes)
        # Weight by how tightly the market pins each vol down: vega over half the bid-ask spread.
        sd = x.iv * np.sqrt(T)
        d1 = np.log(forwards[i] / x.strike) / sd + sd / 2
        vega = spot * np.sqrt(T) * np.exp(-d1**2 / 2) / np.sqrt(2 * np.pi)
        w = np.sqrt(vega / np.maximum((x.ask - x.bid) / 2, 0.01)).to_numpy()
        w = w / np.sqrt((w**2).sum())
        add(i, x.iv.to_numpy() * w, H * w[:, None], A, b)
        add(i, np.zeros(n - 2), smoothing * curvature, A, b)
        add(i, np.full(n, 0.01), np.eye(n), G, h)
        # Butterfly. At a node the call's strike slope jumps by vega times the jump in the vol's
        # slope, so a concave kink is a negative probability. Vols must be convex across nodes.
        add(i, np.zeros(n - 2), curvature, G, h)
        # Calendar. Total variance v(T)^2 T must rise along fixed forward moneyness. With v linear
        # in T it rises across the whole interval exactly when v1 (3 T1 - T0) >= 2 T1 v0.
        if i:
            T0 = tenors[i - 1]
            ratio = 2 * T / (3 * T - T0)
            grid = nodes * forwards[i] / forwards[i - 1]
            rows = np.zeros((2 * n, size))
            rows[:n, i * n:(i + 1) * n] = hat_matrix(grid, nodes)
            rows[:n, (i - 1) * n:i * n] = -ratio * np.eye(n)
            rows[n:, i * n:(i + 1) * n] = np.eye(n)
            rows[n:, (i - 1) * n:i * n] = -ratio * hat_matrix(nodes * forwards[i - 1] / forwards[i], nodes)
            G.append(rows)
            h.append(np.zeros(2 * n))

    A, b, G, h = np.vstack(A), np.concatenate(b), np.vstack(G), np.concatenate(h)
    if arbitrage_free:
        scale = np.linalg.norm(G, axis=1)
        vols = least_squares_with_inequalities(A, b, G / scale[:, None], h / scale)
    else:
        vols = np.linalg.lstsq(A, b, rcond=None)[0]
    vols = np.maximum(vols, 0.01).reshape(len(tenors), n)
    return pe.VolatilitySurface(tenors, nodes.tolist(), vols.tolist()), tenors, nodes, vols


def dense_arbitrage_check(surface, spot, discount, dividend, tenors):
    """Look between the nodes too: 400 strikes, at every tenor and three times inside each interval.

    Returns (calendar failures, butterfly failures, points tested) inside the node range."""
    times = np.unique(np.concatenate([np.linspace(a, b, 5) for a, b in zip(tenors, tenors[1:])]))
    lo, hi = STRIKE_NODES[0] * spot, STRIKE_NODES[-1] * spot
    calendar = butterfly = tested = 0
    previous = None
    for T in times:
        forward = spot * np.exp((discount.get_rate(T) - dividend.get_rate(T)) * T)
        K = np.linspace(lo, hi, 400)
        v = np.array([surface.get_volatility(T, k) for k in K])
        d1 = np.log(forward / K) / (v * np.sqrt(T)) + v * np.sqrt(T) / 2
        call = forward * ndtr(d1) - K * ndtr(d1 - v * np.sqrt(T))
        butterfly += int((np.diff(call, 2) < -1e-10 * spot).sum())
        tested += len(K)
        if previous is not None:
            T0, forward0 = previous
            moved = K * forward / forward0
            inside = (moved >= lo) & (moved <= hi)
            w0 = np.array([surface.get_volatility(T0, k)**2 * T0 for k in K[inside]])
            w1 = np.array([surface.get_volatility(T, k)**2 * T for k in moved[inside]])
            calendar += int((w1 < w0 - 1e-10).sum())
        previous = T, forward
    return calendar, butterfly, tested


def score(quotes, spot, surface, dividend):
    """Vol error in vol points, and price error against the bid-ask spread, using the American pricer."""
    vol = np.array([surface.get_volatility(t, k) for t, k in zip(quotes["T"], quotes.strike)])
    q = np.array([dividend.get_rate(t) for t in quotes["T"]])
    model = np.array([pe.price_american(spot, k, t, r, d, v, c == "C").price for k, t, r, d, v, c in
                      zip(quotes.strike, quotes["T"], quotes.r, q, vol, quotes.type)])
    error = model - quotes.mid.to_numpy()
    return pd.DataFrame({
        "T": quotes["T"].to_numpy(), "vol_error": 100 * (vol - quotes.iv.to_numpy()), "price_error": error,
        "inside_spread": (model >= quotes.bid.to_numpy() - 1e-9) & (model <= quotes.ask.to_numpy() + 1e-9)})


def summary(s):
    return {"quotes": int(len(s)), "vol_rmse_points": float(np.sqrt((s.vol_error**2).mean())),
            "vol_median_abs_points": float(s.vol_error.abs().median()),
            "price_median_abs_usd": float(s.price_error.abs().median()),
            "inside_bid_ask": float(s.inside_spread.mean())}


def calibrate_day(args):
    day, chain, par_table = args
    spot = float(chain.underlying_close.iloc[0])
    discount, yields_date = discount_curve(par_table, day)
    quotes, dividends = quotes_for_day(chain, spot, discount)
    dividend = pe.YieldCurve(list(dividends), list(dividends.values()))

    held = quotes.groupby("T").cumcount() % 3 == 1
    train, test = quotes[~held], quotes[held]
    surface, *_ = fit_surface(train, spot)
    in_sample, strikes_out = score(train, spot, surface, dividend), score(test, spot, surface, dividend)

    # Every second interior expiry removed entirely, along with its dividend yield.
    Ts = sorted(dividends)
    out = set(Ts[1:-1:2])
    sparse = pe.YieldCurve([t for t in Ts if t not in out], [dividends[t] for t in Ts if t not in out])
    is_out = quotes["T"].isin(out)
    surface_t, *_ = fit_surface(quotes[~is_out], spot)
    expiries_out = score(quotes[is_out], spot, surface_t, sparse)

    final, tenors, nodes, vols = fit_surface(quotes, spot)
    arbitrage = final.check_arbitrage(spot, discount, dividend)
    unconstrained, *_ = fit_surface(quotes, spot, arbitrage_free=False)
    before = unconstrained.check_arbitrage(spot, discount, dividend)
    dense = dense_arbitrage_check(final, spot, discount, dividend, tenors)
    atm = float(final.get_volatility(0.25, spot))
    return {"date": day, "yields_date": yields_date, "spot": spot, "expiries": len(Ts), "atm_3m_vol": atm,
            "in_sample": summary(in_sample), "held_out_strikes": summary(strikes_out), "held_out_expiries": summary(expiries_out),
            "calendar_violations": arbitrage.calendar_violations, "butterfly_violations": arbitrage.butterfly_violations,
            "unconstrained_violations": before.calendar_violations + before.butterfly_violations,
            "dense_calendar": dense[0], "dense_butterfly": dense[1], "dense_points": dense[2], "nodes": int(vols.size),
            "surface": {"tenors": tenors, "strikes": nodes.tolist(), "vols": vols.round(5).tolist()},
            "discount": {"tenors": discount.tenors, "zero_rates": discount.zero_rates},
            "dividend": {"tenors": Ts, "yields": [dividends[t] for t in Ts]}}, (in_sample, strikes_out, expiries_out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", nargs="*", help="dates such as 2026-11-30; default all")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    options = parser.parse_args()
    chains, par_table = load_market()
    days = options.days or sorted(chains.date.unique())
    jobs = [(d, chains[chains.date == d], par_table) for d in days]
    with ProcessPoolExecutor(options.workers) as pool:
        results = list(pool.map(calibrate_day, jobs))

    print(f"{'date':<11}{'spot':>8}{'3m vol':>8} | held-out strikes: n, vol RMSE, in spread | held-out expiries: n, vol RMSE, in spread | violations: unconstrained, node, dense")
    for day, _ in results:
        s, e = day["held_out_strikes"], day["held_out_expiries"]
        print(f"{day['date']:<11}{day['spot']:>8.2f}{100 * day['atm_3m_vol']:>7.1f}% | {s['quotes']:>6}{s['vol_rmse_points']:>10.2f}{s['inside_bid_ask']:>11.0%}"
              f"            | {e['quotes']:>6}{e['vol_rmse_points']:>10.2f}{e['inside_bid_ask']:>11.0%}             | {day['unconstrained_violations']}, {day['calendar_violations'] + day['butterfly_violations']}, {day['dense_calendar']}/{day['dense_butterfly']} of {day['dense_points']}")
    overall = {name: summary(pd.concat([scores[i] for _, scores in results]))
               for i, name in enumerate(["in_sample", "held_out_strikes", "held_out_expiries"])}
    for name, value in overall.items():
        print(name, json.dumps({k: round(v, 4) for k, v in value.items()}))
    if not options.days:
        table = [{k: v for k, v in day.items() if k not in ("surface", "discount", "dividend")} for day, _ in results]
        (HERE / "results" / "summary.json").write_text(json.dumps({"overall": overall, "days": table}, indent=1) + "\n")
        last = results[-1][0]
        (HERE / "results" / f"market_{last['date']}.json").write_text(json.dumps(
            {k: last[k] for k in ("date", "yields_date", "spot", "discount", "dividend", "surface")}, indent=1) + "\n")


if __name__ == "__main__":
    main()

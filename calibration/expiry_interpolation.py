"""Why is an unseen expiry harder to price than an unseen strike?

    PYTHONPATH=build python calibration/expiry_interpolation.py

Every second expiry is left out of the fit, as in calibrate_spy.py, and its implied vols are
interpolated from the expiries on either side in three ways:
  * vol: the engine's rule, volatility linear in calendar time at a fixed strike;
  * variance: total variance linear in calendar time at fixed forward moneyness;
  * trading: the same, but time counted in trading days, so weekends and holidays add none.
The third has no fitted parameter. It was tried after seeing the errors of the first two, on the
same 20 days. clock_out_of_sample.py tests it, unchanged, on three other years.
"""
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import calibrate_spy as calibration

# NYSE full-day closures over the life of the options used, here and in clock_out_of_sample.py.
HOLIDAYS = ["2020-01-20", "2020-02-17", "2020-04-10", "2020-05-25", "2020-07-03", "2020-09-07", "2020-11-26", "2020-12-25",
            "2021-01-01", "2021-01-18", "2021-02-15", "2021-04-02", "2021-05-31", "2021-07-05", "2021-09-06", "2021-11-25",
            "2021-12-24", "2022-01-17", "2022-02-21", "2022-04-15", "2022-05-30", "2022-06-20", "2022-07-04", "2022-09-05",
            "2022-11-24", "2022-12-26", "2023-01-02", "2023-01-16", "2023-02-20", "2023-04-07", "2023-05-29", "2023-06-19",
            "2023-07-04", "2023-09-04", "2023-11-23", "2023-12-25", "2024-01-01", "2024-01-15", "2024-02-19", "2024-03-29",
            "2024-05-27", "2024-06-19", "2024-07-04", "2024-09-02", "2024-11-28", "2024-12-25", "2025-01-01", "2025-01-20",
            "2025-02-17", "2026-11-26", "2026-12-25", "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31",
            "2027-06-18", "2027-07-05", "2027-09-06", "2027-11-25", "2027-12-24", "2028-01-17", "2028-02-21",
            "2028-04-14", "2028-05-29", "2028-06-19", "2028-07-04", "2028-09-04", "2028-11-23", "2028-12-25",
            "2029-01-01", "2029-01-15"]


def trading_days(day, T):
    return np.busday_count(np.datetime64(day), np.datetime64(day) + np.timedelta64(round(365 * T), "D"), holidays=HOLIDAYS)


def errors_for_day(job):
    day, chain, par_table = job
    spot = float(chain.underlying_close.iloc[0])
    discount, _ = calibration.discount_curve(par_table, day)
    quotes, dividends = calibration.quotes_for_day(chain, spot, discount)
    expiries = sorted(dividends)
    forward = {T: spot * np.exp((discount.get_rate(T) - dividends[T]) * T) for T in expiries}
    kept = [T for i, T in enumerate(expiries) if i % 2 == 0 or i == len(expiries) - 1]
    surface, *_ = calibration.fit_surface(quotes[quotes["T"].isin(kept)], spot)

    rows = []
    for T, x in quotes[~quotes["T"].isin(kept)].groupby("T"):
        before, after = max(t for t in kept if t < T), min(t for t in kept if t > T)
        strikes = x.strike.to_numpy(float)
        variance = [np.array([surface.get_volatility(t, k * forward[t] / forward[T])**2 * t for k in strikes])
                    for t in (before, after)]
        calendar = (T - before) / (after - before)
        n0, n, n1 = (trading_days(day, t) for t in (before, T, after))
        trading = (n - n0) / (n1 - n0)
        rows.append(pd.DataFrame({
            "days": round(365 * T), "iv": x.iv.to_numpy(), "w0": variance[0], "w1": variance[1],
            "d0": round(365 * before), "d1": round(365 * after), "n0": n0, "n": n, "n1": n1,
            "vol": np.array([surface.get_volatility(T, k) for k in strikes]) - x.iv.to_numpy(),
            "variance": np.sqrt(((1 - calendar) * variance[0] + calendar * variance[1]) / T) - x.iv.to_numpy(),
            "trading": np.sqrt(((1 - trading) * variance[0] + trading * variance[1]) / T) - x.iv.to_numpy()}))
    return pd.concat(rows).assign(date=day)


def main():
    chains, par_table = calibration.load_market()
    jobs = [(d, chains[chains.date == d], par_table) for d in sorted(chains.date.unique())]
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        errors = pd.concat(pool.map(errors_for_day, jobs))

    rms = lambda x: 100 * np.sqrt((x**2).mean())
    names = ["vol", "variance", "trading"]
    print(f"{len(errors)} held-out quotes. Error in vol points, RMS (median absolute):")
    for name in names:
        print(f"  {name:<9}{rms(errors[name]):.3f}  ({100 * errors[name].abs().median():.3f})")
    print("RMS by days to expiry:")
    print(errors.groupby(pd.cut(errors.days, [0, 30, 60, 120, 800]), observed=True)[names].agg(rms).round(3).to_string())
    daily = errors.groupby("date")[names].agg(rms)
    print(f"Days on which trading time beats the engine's rule: {(daily.trading < daily.vol).sum()} of {len(daily)}; "
          f"beats calendar variance: {(daily.trading < daily.variance).sum()}")
    shift = errors.groupby(["date", "days"]).vol.transform("mean")
    print(f"Share of the engine rule's squared error that is one common shift per expiry: {(shift**2).mean() / (errors.vol**2).mean():.0%}")


if __name__ == "__main__":
    main()

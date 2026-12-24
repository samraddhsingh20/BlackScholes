"""Does the trading-day clock work on data nobody had looked at?

    PYTHONPATH=build python calibration/clock_out_of_sample.py --csv spy_2020_2022.csv

expiry_interpolation.py found, after looking at November 2026, that interpolating total variance in
trading days beats calendar days. This runs the same code, unchanged, on SPY quotes for 2020 to 2022.

Fixed before the first run on this data:
  * days: every fourth trading day, so that all weekdays are covered evenly;
  * the filters, the surface fit, the held-out expiries and the three rules of expiry_interpolation.py;
  * main result: the root-mean-square error of the trading rule against the calendar-variance rule, with
    a 95% interval from resampling whole months, because neighbouring days share the same expiries;
  * second question: if a closed day counts as a fraction f of an open day, which f is best on
    2020 and 2021, and does it beat f = 0 on 2022?

Changed after the first run: only the solver inside calibrate_spy.fit_surface. It had returned a wrong
surface without an error on 4 of the 190 days. All 190 days are kept.

Data: "$SPY Option Chains - Q1 2020 - Q4 2022", Kaggle, kylegraupe, listed there as CC0 and sourced from
optionsdx.com. It needs a Kaggle account, and it is not redistributed here.
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import calibrate_spy as calibration
import expiry_interpolation as clock

RULES = ["vol", "variance", "trading"]


def load_chains(path):
    side = lambda s: ["QUOTE_DATE", "EXPIRE_DATE", "UNDERLYING_LAST", "STRIKE", f"{s}_BID", f"{s}_ASK"]
    raw = pd.read_csv(path, skipinitialspace=True, usecols=lambda c: c.strip(" []\ufeff") in set(side("C") + side("P")), low_memory=False)
    raw.columns = [c.strip(" []\ufeff") for c in raw.columns]
    days = sorted(raw.QUOTE_DATE.str.strip().unique())[::4]
    raw = raw[raw.QUOTE_DATE.str.strip().isin(days)]
    parts = []
    for s in "CP":
        part = raw[side(s)].copy()
        part.columns = ["date", "expiration", "underlying_close", "strike", "bid", "ask"]
        parts.append(part.assign(type=s))
    chains = pd.concat(parts, ignore_index=True)
    for column in ("underlying_close", "strike", "bid", "ask"):
        chains[column] = pd.to_numeric(chains[column], errors="coerce")
    chains["date"], chains["expiration"] = chains.date.str.strip(), chains.expiration.str.strip()
    chains = chains.dropna().drop_duplicates(["date", "expiration", "strike", "type"])
    return calibration.filter_quotes(chains)


def attempt(job):
    try:
        return clock.errors_for_day(job)
    except Exception as error:  # reported below, never dropped silently
        return f"{job[0]}: {type(error).__name__}: {error}"


def rms(x):
    return 100 * np.sqrt(np.mean(np.square(x)))


def with_fraction(e, f):
    """Error when a closed day counts as f of an open day. f = 0 is the trading rule, f = 1 the calendar."""
    clock_at = lambda n, d: n + f * (d - n)
    a, b, c = clock_at(e.n0, e.d0), clock_at(e.n, e.days), clock_at(e.n1, e.d1)
    u = (b - a) / (c - a)
    return np.sqrt(((1 - u) * e.w0 + u * e.w1) / (e.days / 365)) - e.iv


def month_interval(e, better, worse, draws=10_000):
    """95% interval for the relative fall in RMS error, resampling whole months."""
    sums = e.assign(b=better**2, w=worse**2).groupby(e.date.str[:7])[["b", "w"]].sum().to_numpy()
    picks = np.random.default_rng(0).integers(len(sums), size=(draws, len(sums)))
    totals = sums[picks].sum(axis=1)
    return np.percentile(1 - np.sqrt(totals[:, 0] / totals[:, 1]), [2.5, 97.5])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--save", help="optional file for the per-quote errors")
    options = parser.parse_args()
    chains = load_chains(options.csv)
    par_table = calibration.load("treasury_par_yields.csv")
    jobs = [(d, x, par_table) for d, x in chains.groupby("date")]
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        results = list(pool.map(attempt, jobs))
    failed = [r for r in results if isinstance(r, str)]
    e = pd.concat([r for r in results if not isinstance(r, str)], ignore_index=True)
    if options.save:
        e.to_pickle(options.save)

    print(f"{len(results) - len(failed)} days, {len(e)} held-out quotes, {len(failed)} days failed")
    for line in failed:
        print("  failed", line)
    report = {"days": len(results) - len(failed), "failed_days": failed, "quotes": len(e), "rms": {}, "median_abs": {}}
    for rule in RULES:
        report["rms"][rule], report["median_abs"][rule] = rms(e[rule]), 100 * float(e[rule].abs().median())
        print(f"  {rule:<9}RMS {report['rms'][rule]:.3f}   median absolute {report['median_abs'][rule]:.3f}")
    low, high = month_interval(e, e.trading, e.variance)
    report["fall_against_variance"] = [1 - report["rms"]["trading"] / report["rms"]["variance"], low, high]
    print("  trading against calendar variance: RMS lower by {:.1%}, 95% interval {:.1%} to {:.1%}".format(*report["fall_against_variance"]))
    print("RMS by year:\n" + e.groupby(e.date.str[:4])[RULES].agg(rms).round(3).to_string())
    print("RMS by days to expiry:\n" + e.groupby(pd.cut(e.days, [0, 30, 60, 120, 800]), observed=True)[RULES].agg(rms).round(3).to_string())
    daily = e.groupby("date")[RULES].agg(rms)
    report["days_won"] = float((daily.trading < daily.variance).mean())
    print(f"Days won against calendar variance: {report['days_won']:.0%}")

    fractions = np.round(np.arange(0, 1.01, 0.05), 2)
    early, late = e[e.date < "2022"], e[e.date >= "2022"]
    fitted = float(min(fractions, key=lambda f: rms(with_fraction(early, f))))
    report["closed_day_fraction"] = fitted
    report["late_rms"] = {str(f): rms(with_fraction(late, f)) for f in (0.0, fitted, 1.0)}
    interval = month_interval(late, with_fraction(late, fitted), with_fraction(late, 0.0))
    report["fall_against_zero_late"] = [float(x) for x in interval]
    print(f"Closed-day fraction chosen on 2020 and 2021: {fitted}. RMS on 2022 by fraction: "
          + ", ".join(f"{f}: {v:.3f}" for f, v in report["late_rms"].items())
          + f". Fall against 0: 95% interval {interval[0]:.1%} to {interval[1]:.1%}")
    out = Path(__file__).resolve().parent / "results" / "clock_out_of_sample.json"
    out.write_text(json.dumps(report, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()

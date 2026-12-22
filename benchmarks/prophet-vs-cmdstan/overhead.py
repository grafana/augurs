"""How much of a cmdstan fit is the round trip, and how much is Stan's iterations.

For each series, times prophet's call to CmdStanModel.optimize as prophet makes
it, and again with iter=1: the files, the process and one iteration. The rest of
m.fit() is prophet's own Python.

    M4_HOURLY=path/to/Hourly-train.csv python -I -W ignore overhead.py
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import prophet

import bench

SERIES = [
    "augurs daily example",
    "peyton-manning (daily)",
    "synthetic 5-min, 30 days",
    "yosemite-temps (5-min)",
    "synthetic 5-min, 90 days",
]


def timed_fit(df, **kwargs):
    """Seconds for m.fit() and for the optimize call inside it."""
    m = prophet.Prophet()
    model = m.stan_backend.model
    real, spent = model.optimize, []

    def optimize(**args):
        t = time.perf_counter()
        try:
            return real(**args)
        finally:
            spent.append(time.perf_counter() - t)

    model.optimize = optimize
    t = time.perf_counter()
    m.fit(df, **kwargs)
    return time.perf_counter() - t, sum(spent)


def main():
    series = bench.all_series()
    print("| series | points | m.fit() | prophet's Python | round trip (iter=1) | Stan's iterations |")
    print("|---|---:|---:|---:|---:|---:|")
    for name in SERIES:
        df = series[name]
        full = np.median([timed_fit(df) for _ in range(3)], axis=0)
        one = np.median([timed_fit(df, iter=1, require_converged=False)[1] for _ in range(3)])
        fit, optimize = full
        print(
            f"| {name} | {len(df):,} | {1e3 * fit:,.0f} ms | {1e3 * (fit - optimize):,.0f} ms "
            f"| {1e3 * one:,.0f} ms | {1e3 * (optimize - one):,.0f} ms |"
        )


if __name__ == "__main__":
    main()

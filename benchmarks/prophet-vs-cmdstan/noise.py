"""Stan-vs-Stan horizon gaps over several perturbations, for one bench case."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd

import bench

name, config = sys.argv[1], sys.argv[2]
df = bench.all_series()[name]
kwargs, bounds, country = bench.configs(name, df)[config]
n = len(df)
freq = pd.infer_freq(df.ds.iloc[:50])
freq = getattr(freq, "freqstr", freq) or df.ds.diff().median()
horizon = pd.date_range(df.ds.iloc[-1], periods=int(0.3 * n) + 1, freq=freq)[1:]
future = pd.DataFrame({"ds": pd.concat([df.ds, pd.Series(horizon)], ignore_index=True)})
if bounds:
    future["cap"], future["floor"] = bounds
rng = float(df.y.max() - df.y.min()) or 1.0
base = bench.run("stan", df, kwargs, bounds, country, future)[2]
gap = lambda y: 100 * float(np.max(np.abs(y - base)[n:]) / rng)
noise = []
for seed in range(1, 11):
    u = np.random.default_rng(seed).uniform(-1, 1, n)
    y = bench.run("stan", df.assign(y=df.y * (1 + 1e-12 * u)), kwargs, bounds, country, future)[2]
    noise.append(gap(y))
ya = bench.run("augurs", df, kwargs, bounds, country, future)[2]
yb = bench.run("backend", df, kwargs, bounds, country, future)[2]
print(f"{name} | {config}: stan vs perturbed stan, horizon gap % over 10 seeds: "
      f"median {np.median(noise):.2f}, max {max(noise):.2f}, all {[round(x, 2) for x in noise]}; augurs {gap(ya):.2f}, backend {gap(yb):.2f}")

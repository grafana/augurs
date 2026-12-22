"""Time Prophet 1.6.0 with cmdstan against augurs on a range of series.

Variants:
- stan: prophet.Prophet with its default CmdStanPy backend.
- backend: prophet.Prophet with augurs' ProphetBackend: Prophet's Python,
  augurs' optimizer and sampler.
- augurs: augurs.Prophet, all Rust.

For each series and configuration it records the fit and predict times
(median of the repeats) and the largest |yhat - stan's yhat| over the history
and a horizon 30% as long, as a fraction of y's range. For MCMC it also
records each variant's divergent draws, draws at the maximum tree depth, and
the minimum bulk ESS and maximum R-hat over k, m, sigma_obs, delta and beta.

    bench.py out.jsonl [--only REGEX] [--repeats N]
"""

import argparse
import json
import logging
import os
import re
import time

import arviz
import numpy as np
import pandas as pd
import prophet
from augurs import Prophet as AugursProphet
from augurs import ProphetBackend

logging.getLogger("prophet").setLevel(logging.ERROR)
logging.getLogger("cmdstanpy").disabled = True

AUGURS_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "crates", "augurs-prophet", "data")
# Prophet's example data, as of its 1.6.0 release.
PROPHET_DATA = "https://raw.githubusercontent.com/facebook/prophet/v1.6.0/examples"
VARIANTS = ["stan", "backend", "augurs"]


class Warnings(logging.Handler):
    """The augurs logger's messages, where both augurs variants report divergences,
    draws at the maximum tree depth and chains moved, as CmdStanPy reports its own."""

    def __init__(self):
        super().__init__(logging.WARNING)
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


AUGURS_WARNINGS = Warnings()
logging.getLogger("augurs").addHandler(AUGURS_WARNINGS)
logging.getLogger("augurs").setLevel(logging.WARNING)
logging.getLogger("augurs").propagate = False


def csv(path):
    df = pd.read_csv(path)
    out = pd.DataFrame({"ds": pd.to_datetime(df["ds"]), "y": df["y"].astype(float)})
    return out.sort_values("ds", ignore_index=True)


def synthetic(step, n, seed=0):
    rng = np.random.default_rng(seed)
    ds = pd.date_range("2024-01-01", periods=n, freq=step)
    d = (ds - ds[0]) / pd.Timedelta(days=1)
    y = (
        100
        + 0.05 * d
        + 10 * np.sin(2 * np.pi * d)
        + 5 * np.sin(2 * np.pi * d / 7)
        + 3 * np.sin(2 * np.pi * d / 365.25)
        + rng.normal(scale=2, size=n)
    )
    return pd.DataFrame({"ds": ds, "y": y})


def m4_sample(k=8, seed=0):
    # The M4 competition's Hourly-train.csv.
    rows = pd.read_csv(os.environ["M4_HOURLY"], index_col=0)
    names = np.random.default_rng(seed).choice(rows.index, size=k, replace=False)
    out = {}
    for name in sorted(names):
        y = rows.loc[name].dropna().to_numpy(float)
        out[f"M4 {name} (hourly)"] = pd.DataFrame(
            {"ds": pd.date_range("2015-01-01", periods=len(y), freq="h"), "y": y}
        )
    return out


def all_series():
    out = {
        "peyton-manning (daily)": csv(f"{PROPHET_DATA}/example_wp_log_peyton_manning.csv"),
        "wp-log-R (daily)": csv(f"{PROPHET_DATA}/example_wp_log_R.csv"),
        "retail-sales (monthly)": csv(f"{PROPHET_DATA}/example_retail_sales.csv"),
        "air-passengers (monthly)": csv(f"{PROPHET_DATA}/example_air_passengers.csv"),
        "yosemite-temps (5-min)": csv(f"{PROPHET_DATA}/example_yosemite_temps.csv"),
        "augurs daily example": csv(f"{AUGURS_DATA}/daily_univariate_ts.csv"),
        "synthetic 1-min, 1 day": synthetic("min", 1440),
        "synthetic 5-min, 7 days": synthetic("5min", 2016),
        "synthetic 5-min, 30 days": synthetic("5min", 8640),
        "synthetic 5-min, 90 days": synthetic("5min", 25920),
        "synthetic hourly, 1 year": synthetic("h", 8760),
        "synthetic daily, 10 years": synthetic("D", 3653),
    }
    out.update(m4_sample())
    return out


def configs(name, df):
    lo, hi = df.y.min(), df.y.max()
    pad = 0.25 * (hi - lo) or 1.0
    span_days = (df.ds.iloc[-1] - df.ds.iloc[0]) / pd.Timedelta(days=1)
    out = {"default": ({}, None, None)}
    if lo > 0:
        out["multiplicative"] = ({"seasonality_mode": "multiplicative"}, None, None)
    out["logistic"] = ({"growth": "logistic"}, (hi + pad, lo - pad), None)
    if span_days >= 60:
        out["US holidays"] = ({}, None, "US")
    if len(df) <= 3000:
        # cmdstan takes minutes to sample longer series.
        out["mcmc 300"] = ({"mcmc_samples": 300}, None, None)
    return out


def build(variant, kwargs, country):
    if variant == "augurs":
        m = AugursProphet(**kwargs)
    else:
        m = prophet.Prophet(**kwargs)
        if variant == "backend":
            m.stan_backend = ProphetBackend()
    if country:
        m.add_country_holidays(country_name=country)
    return m


def run(variant, df, kwargs, bounds, country, future, seed=1):
    """Fit and predict: the seconds each took, the forecast's yhat, and the model."""
    train = df.copy()
    if bounds:
        train["cap"], train["floor"] = bounds
    m = build(variant, kwargs, country)
    AUGURS_WARNINGS.messages.clear()
    t0 = time.perf_counter()
    if kwargs.get("mcmc_samples"):
        m.fit(train, seed=seed)
    else:
        m.fit(train)
    t1 = time.perf_counter()
    fc = m.predict(future)
    t2 = time.perf_counter()
    return t1 - t0, t2 - t1, np.asarray(fc["yhat"], float), m


def diagnostics(variant, m, chains=4):
    """An MCMC fit's divergent draws, draws at the maximum tree depth, chains
    moved (augurs only), and minimum bulk ESS and maximum R-hat over its
    parameters, from arviz."""
    if variant == "stan":
        fit = m.stan_backend.stan_fit
        cols = [
            i
            for i, c in enumerate(fit.column_names)
            if c in ("k", "m", "sigma_obs") or c.startswith(("delta[", "beta["))
        ]
        draws = fit.draws()[:, :, cols].transpose(1, 0, 2)
        out = {"divergences": int(fit.divergences.sum()), "max_depth_hits": int(fit.max_treedepths.sum())}
    else:
        p = json.loads(m.to_json(False))["samples"] if variant == "augurs" else m.params
        draws = np.column_stack([p["k"], p["m"], p["sigma_obs"], p["delta"], p["beta"]])
        # augurs returns each chain's draws together.
        draws = draws.reshape(chains, -1, draws.shape[1])
        text = " ".join(AUGURS_WARNINGS.messages)

        def count(pattern):
            match = re.search(pattern, text)
            return int(match.group(1)) if match else 0

        out = {
            "divergences": count(r"(\d+) of \d+ draws ended in a divergence"),
            "max_depth_hits": count(r"(\d+) of \d+ draws hit the maximum tree depth"),
            "chains_moved": count(r"(\d+) chains? (?:was|were) far behind"),
        }
    # draws is (chain, draw, parameter).
    out["draws"] = draws.shape[0] * draws.shape[1]
    out["min_ess"] = float(np.nanmin(arviz.ess(draws)))
    out["max_rhat"] = float(np.nanmax(arviz.rhat(draws)))
    return out


def perturbed(df):
    """y times 1 + 1e-12 u: how far Stan's MAP fit moves when nothing real changes."""
    u = np.random.default_rng(1).uniform(-1, 1, len(df))
    return df.assign(y=df.y * (1 + 1e-12 * u))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--only", default="")
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    series = all_series()
    # Warm up every variant once, so no timing includes loading.
    warm = series["augurs daily example"]
    for v in VARIANTS:
        run(v, warm, {}, None, None, warm[["ds"]])
    with open(args.out, "a") as f:
        for name, df in series.items():
            n = len(df)
            freq = pd.infer_freq(df.ds.iloc[:50])
            freq = getattr(freq, "freqstr", freq) or df.ds.diff().median()
            horizon = pd.date_range(df.ds.iloc[-1], periods=int(0.3 * n) + 1, freq=freq)[1:]
            for config, (kwargs, bounds, country) in configs(name, df).items():
                if args.only and not re.search(args.only, f"{name} | {config}"):
                    continue
                future = pd.DataFrame({"ds": pd.concat([df.ds, pd.Series(horizon)], ignore_index=True)})
                if bounds:
                    future["cap"], future["floor"] = bounds
                repeats = 1 if "mcmc" in config else args.repeats
                rec = {"series": name, "n": n, "config": config}
                yhat = {}
                for v in VARIANTS:
                    fits, preds = [], []
                    try:
                        for _ in range(repeats):
                            fit_s, pred_s, yhat[v], m = run(v, df, kwargs, bounds, country, future)
                            fits.append(fit_s)
                            preds.append(pred_s)
                        rec[f"{v}_fit"] = float(np.median(fits))
                        rec[f"{v}_predict"] = float(np.median(preds))
                        if "mcmc" in config:
                            rec.update({f"{v}_{k}": x for k, x in diagnostics(v, m).items()})
                    except Exception as e:  # noqa: BLE001 - failures are results
                        rec[f"{v}_error"] = f"{type(e).__name__}: {e}"[:300]
                # Stan's noise floor: refitted on perturbed y, or sampled with another seed.
                try:
                    if "mcmc" in config:
                        yhat["noise"] = run("stan", df, kwargs, bounds, country, future, seed=2)[2]
                    else:
                        yhat["noise"] = run("stan", perturbed(df), kwargs, bounds, country, future)[2]
                except Exception as e:  # noqa: BLE001
                    rec["noise_error"] = f"{type(e).__name__}: {e}"[:300]
                rng = float(df.y.max() - df.y.min()) or 1.0
                for v in ["noise", "backend", "augurs"]:
                    if v in yhat and "stan" in yhat:
                        d = np.abs(yhat[v] - yhat["stan"]) / rng
                        rec[f"{v}_history_gap"] = float(np.nanmax(d[:n]))
                        rec[f"{v}_horizon_gap"] = float(np.nanmax(d[n:]))
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()

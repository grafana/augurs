"""MCMC in augurs.Prophet, compared with the `prophet` package."""

import logging
from pathlib import Path

import numpy as np
import pytest

prophet = pytest.importorskip("prophet")
pd = pytest.importorskip("pandas")

from augurs import Prophet  # noqa: E402


def daily_df(n=365):
    rng = np.random.default_rng(0)
    t = np.arange(n)
    y = 10 + 0.01 * t + 2 * np.sin(2 * np.pi * t / 7) + rng.normal(scale=0.3, size=n)
    return pd.DataFrame({"ds": pd.date_range("2024-01-01", periods=n, freq="D"), "y": y})


def test_mcmc_matches_prophet():
    df = daily_df()
    future = pd.DataFrame({"ds": pd.date_range(df["ds"].iloc[0], periods=len(df) + 30, freq="D")})
    stan = prophet.Prophet(mcmc_samples=300).fit(df, seed=1, show_progress=False).predict(future)
    native = Prophet(mcmc_samples=300).fit(df, seed=1).predict(future)
    assert set(native) == set(stan.columns) - {"cap", "floor"}
    y_range = df["y"].max() - df["y"].min()
    for col in ["yhat", "trend", "weekly", "additive_terms"]:
        np.testing.assert_allclose(native[col], stan[col], atol=0.01 * y_range, err_msg=col)
    # Intervals, which come from the draws, up to Monte Carlo error.
    for col in ["yhat", "trend", "weekly", "additive_terms"]:
        for bound in ["_lower", "_upper"]:
            np.testing.assert_allclose(
                native[col + bound], stan[col + bound], atol=0.05 * y_range, err_msg=col + bound
            )
    # Unlike with an optimized model, the components are uncertain.
    assert (native["weekly_upper"] - native["weekly_lower"]).min() > 0


def test_mcmc_options():
    df = daily_df()
    a = Prophet(mcmc_samples=100, uncertainty_samples=0).fit(df, seed=2, chains=2).predict()
    b = Prophet(mcmc_samples=100, uncertainty_samples=0).fit(df, seed=2, chains=2).predict()
    np.testing.assert_array_equal(a["yhat"], b["yhat"])
    with pytest.raises(TypeError, match="algorithm"):
        Prophet(mcmc_samples=100).fit(df, algorithm="Newton")
    # CmdStanPy's run options are ignored, as by ProphetBackend.sampling.
    Prophet(mcmc_samples=20, uncertainty_samples=0).fit(df, show_progress=False, iter_sampling=5)
    with pytest.raises(RuntimeError, match="samples"):
        Prophet(mcmc_samples=1).fit(df)


def test_mcmc_rescue_warns(caplog):
    # With this seed, a chain on this logistic trend is far behind the others
    # early in warmup, as in the Rust crate's tests, and is moved to the best.
    path = Path(__file__).parents[2] / "augurs-prophet" / "data" / "daily_univariate_ts.csv"
    df = pd.read_csv(path, parse_dates=["ds"]).assign(cap=80.0)
    for rescue in [True, False]:
        caplog.clear()
        model = Prophet(growth="logistic", mcmc_samples=100, uncertainty_samples=0)
        with caplog.at_level(logging.WARNING, logger="augurs"):
            model.fit(df, iter_warmup=150, seed=1, rescue_chains=rescue)
        assert ("1 chain was far behind the best" in caplog.text) == rescue


def test_mcmc_round_trip():
    df = daily_df()
    unfitted = Prophet.from_json(Prophet(mcmc_samples=100, uncertainty_samples=0).to_json())
    fitted = unfitted.fit(df, seed=1)
    loaded = Prophet.from_json(fitted.to_json())
    # The draws are kept, so the components still get intervals.
    np.testing.assert_allclose(loaded.predict()["yhat"], fitted.predict()["yhat"], rtol=1e-12)
    assert "weekly_lower" not in loaded.predict()
    with_bounds = Prophet.from_json(Prophet(mcmc_samples=100).fit(df, seed=1).to_json()).predict()
    assert (with_bounds["weekly_upper"] - with_bounds["weekly_lower"]).min() > 0


def test_mcmc_holidays_total():
    # The total of the holidays gets bounds from the draws, as in Prophet.
    df = daily_df()
    holidays = pd.DataFrame(
        {
            "holiday": ["a", "a", "b"],
            "ds": pd.to_datetime(["2024-03-01", "2024-09-01", "2024-06-01"]),
            "lower_window": [-1, -1, 0],
            "upper_window": [1, 1, 2],
        }
    )
    stan = prophet.Prophet(holidays=holidays, mcmc_samples=300)
    stan = stan.fit(df, seed=1, show_progress=False).predict(df[["ds"]])
    native = Prophet(holidays=holidays, mcmc_samples=300).fit(df, seed=1).predict()
    y_range = df["y"].max() - df["y"].min()
    np.testing.assert_allclose(native["holidays"], stan["holidays"], atol=0.01 * y_range)
    for bound in ["_lower", "_upper"]:
        np.testing.assert_allclose(
            native["holidays" + bound], stan["holidays" + bound], atol=0.05 * y_range
        )
    on_holiday = native["holidays_upper"] > native["holidays_lower"]
    assert on_holiday.sum() == 9

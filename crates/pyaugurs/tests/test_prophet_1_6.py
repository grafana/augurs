"""Prophet 1.6 behaviour in augurs.Prophet, compared with the `prophet` package."""

import datetime
import json

import numpy as np
import pytest

prophet = pytest.importorskip("prophet")
pd = pytest.importorskip("pandas")

import augurs  # noqa: E402
from augurs import Prophet  # noqa: E402
from test_prophet_holidays import assert_matches, daily_df  # noqa: E402


def test_changepoint_window_matches_prophet():
    # The trend steepens halfway through 2022, inside the window.
    df = daily_df()
    after = df["ds"] >= "2022-07-01"
    df.loc[after, "y"] += 0.01 * np.arange(after.sum())
    window = ("2022-01-01", datetime.date(2022, 12, 31))
    future = pd.DataFrame({"ds": pd.date_range("2021-01-01", "2024-06-30", freq="D")})
    stan = prophet.Prophet(changepoint_range=window, uncertainty_samples=0).fit(df).predict(future)
    native = Prophet(changepoint_range=window, uncertainty_samples=0).fit(df).predict(future)
    assert_matches(native, stan, ["yhat", "trend", "weekly", "yearly"], atol=0.01)


def test_changepoint_window_ties_match_prophet():
    # Six dates in the window and 2 changepoints put the first at index 2.5,
    # which Prophet rounds to even: Jan 23, not Jan 24.
    ds = pd.date_range("2020-01-01", "2020-02-15", freq="D")
    t = np.arange(len(ds), dtype=float)
    kink = 22  # Jan 23
    df = pd.DataFrame({"ds": ds, "y": np.where(t < kink, t, kink + 3 * (t - kink))})
    opts = {
        "changepoint_range": ("2020-01-21", "2020-01-26"),
        "n_changepoints": 2,
        "changepoint_prior_scale": 10.0,
        "yearly_seasonality": False,
        "weekly_seasonality": False,
        "daily_seasonality": False,
        "uncertainty_samples": 0,
    }
    stan = prophet.Prophet(**opts).fit(df).predict(df[["ds"]])
    native = Prophet(**opts).fit(df).predict(df[["ds"]])
    assert_matches(native, stan, ["yhat", "trend"], atol=0.05)


@pytest.mark.parametrize(
    "window, match",
    [
        (("2022-01-01",), "must be \\(start, end\\)"),
        ((1, 2), "not numbers"),
        (("2022-01-01", "soon"), "valid dates"),
        (("2022-01-01", pd.NaT), "valid dates"),
        ((pd.Timestamp("2022-01-01", tz="UTC"), "2022-06-01"), "timezone"),
        (("2022-01-01T00:00:00+05:00", "2022-06-01"), "timezone"),
        (("2022-06-01", "2022-01-01"), "start must be before its end"),
    ],
)
def test_invalid_changepoint_window(window, match):
    for model in [prophet.Prophet, Prophet]:
        with pytest.raises(ValueError, match=match):
            model(changepoint_range=window)


@pytest.mark.parametrize("value", [["2022-01-01", "2022-06-01"], "0.8"])
def test_invalid_changepoint_range(value):
    for model in [prophet.Prophet, Prophet]:
        with pytest.raises(ValueError, match="must be a number in \\[0, 1\\] or a \\(start, end\\) tuple"):
            model(changepoint_range=value)


def test_changepoint_window_outside_data():
    window = ("2030-01-01", "2030-12-31")
    with pytest.raises(ValueError, match="overlap the training data"):
        prophet.Prophet(changepoint_range=window).fit(daily_df())
    with pytest.raises(ValueError, match="overlap the training data"):
        Prophet(changepoint_range=window).fit(daily_df())


@pytest.mark.parametrize("yearly", ["auto", True, 10])
def test_yearly_order_matches_prophet(yearly):
    # Monthly data can't identify all 10 default yearly harmonics.
    rng = np.random.default_rng(0)
    ds = pd.date_range("2018-01-01", periods=72, freq="MS")
    t = np.arange(72)
    y = 10 + 0.05 * t + np.sin(2 * np.pi * t / 12) + rng.normal(scale=0.1, size=72)
    df = pd.DataFrame({"ds": ds, "y": y})
    future = pd.DataFrame({"ds": pd.date_range("2018-01-01", "2025-12-31", freq="D")})
    opts = dict(yearly_seasonality=yearly, uncertainty_samples=0)
    stan = prophet.Prophet(**opts).fit(df).predict(future)
    native = Prophet(**opts).fit(df).predict(future)
    assert_matches(native, stan, ["yhat", "yearly"], atol=0.05)


def test_nan_holiday_window():
    holidays = pd.DataFrame(
        {"holiday": "launch", "ds": pd.to_datetime(["2022-06-01"]), "lower_window": [np.nan], "upper_window": [1]}
    )
    with pytest.raises(ValueError, match="Found a NaN in holidays dataframe"):
        prophet.Prophet(holidays=holidays)
    with pytest.raises(ValueError, match="Found a NaN in holidays dataframe"):
        Prophet(holidays=holidays)


@pytest.mark.parametrize(
    "build, match",
    [
        (lambda m: m(growth="exp"), 'Parameter "growth" should be "linear", "logistic" or "flat".'),
        (lambda m: m().add_seasonality(name="m", period=30, fourier_order=0), "Fourier Order must be > 0"),
        (lambda m: m().add_seasonality(name="m", period=30, fourier_order=-1), "Fourier Order must be > 0"),
    ],
)
def test_errors_match_prophet(build, match):
    for model in [prophet.Prophet, Prophet]:
        with pytest.raises(ValueError, match=match):
            build(model)


def regressor_df():
    # As in Prophet's tests: y follows a random walk, the regressor.
    rng = np.random.default_rng(12345)
    n = 90
    reg = rng.normal(0, 0.5, n).cumsum()
    y = 0.5 * reg + rng.normal(0, 0.25, n)
    return pd.DataFrame({"ds": pd.date_range("2020-01-01", periods=n, freq="D"), "y": y, "reg": reg})


def fit_with_predictor(model, regressor_predictor=True):
    model.add_regressor("reg", regressor_predictor=regressor_predictor)
    return model.fit(regressor_df().iloc[:70])


def prophet_model(**kwargs):
    """Prophet, optimizing with augurs.

    This data's likelihood is flat enough that Stan's and augurs' optimizers
    stop up to 0.14 apart, so compare with the same optimizer instead.
    """
    augurs.register_prophet_backend()
    return prophet.Prophet(stan_backend="AUGURS", **kwargs)


def test_regressor_predictor_matches_prophet():
    stan_model = fit_with_predictor(prophet_model())
    native_model = fit_with_predictor(Prophet())
    # The history and 20 days after it, without the regressor.
    stan = stan_model.predict(stan_model.make_future_dataframe(periods=20))
    native = native_model.predict(native_model.make_future_dataframe(periods=20))
    assert_matches(native, stan, ["yhat", "trend", "reg", "extra_regressors_additive"], atol=1e-3)
    # The regressor's forecast widens the intervals after the history as much.
    width = lambda f: (f["yhat_upper"] - f["yhat_lower"]).to_numpy()[70:]
    np.testing.assert_allclose(width(native), width(stan), rtol=0.15)
    base = Prophet().add_regressor("reg").fit(regressor_df().iloc[:70])
    assert width(native).mean() > 1.5 * width(base.predict(regressor_df())).mean()


def test_regressor_predictor_dates_in_any_order():
    model = fit_with_predictor(Prophet(uncertainty_samples=0))
    # The last 10 days of the history and 20 after it.
    future = regressor_df().iloc[60:][["ds"]]
    expected = model.predict(future)
    pd.testing.assert_frame_equal(model.predict(future.sample(frac=1, random_state=0)), expected)
    # A ds index next to the ds column is fine too.
    pd.testing.assert_frame_equal(model.predict(future.set_index("ds", drop=False)), expected)


def test_regressor_predictor_fills_gaps():
    train = regressor_df().iloc[:70]
    model = fit_with_predictor(Prophet(uncertainty_samples=0))
    # The dates merged with the training data, so the regressor is NaN after
    # the history, as in Prophet's docs; and missing a day in it.
    future = model.make_future_dataframe(periods=20).merge(train[["ds", "reg"]], how="left")
    future.loc[3, "reg"] = np.nan
    pd.testing.assert_frame_equal(model.predict(future), model.predict(future[["ds"]]))
    # Without a model to fill them in, as in Prophet, gaps are an error.
    for model in [prophet_model, Prophet]:
        plain = model(uncertainty_samples=0).add_regressor("reg").fit(train)
        with pytest.raises(ValueError, match="Found NaN in column 'reg'"):
            plain.predict(future)


def test_regressor_predictor_options():
    future = regressor_df().iloc[70:][["ds"]]
    options = {"growth": "flat", "weekly_seasonality": False}
    stan = fit_with_predictor(prophet_model(uncertainty_samples=0), options).predict(future)
    native = fit_with_predictor(Prophet(uncertainty_samples=0), options).predict(future)
    assert_matches(native, stan, ["yhat", "reg"], atol=1e-3)
    # As in Prophet, a false value, an empty dict included, forecasts nothing.
    for model in [prophet_model, Prophet]:
        for value in [False, {}]:
            fitted = fit_with_predictor(model(), value)
            with pytest.raises(ValueError, match="Regressor 'reg' missing from dataframe"):
                fitted.predict(future)
    with pytest.raises(TypeError, match="unexpected keyword argument 'tau'"):
        Prophet().add_regressor("reg", regressor_predictor={"tau": 1.0})
    with pytest.raises(NotImplementedError, match="mcmc_samples"):
        Prophet().add_regressor("reg", regressor_predictor={"mcmc_samples": 10})


def test_regressor_predictor_round_trip():
    model = fit_with_predictor(Prophet(uncertainty_samples=0))
    future = regressor_df().iloc[60:][["ds"]]
    expected = model.predict(future)
    pd.testing.assert_frame_equal(Prophet.from_json(model.to_json()).predict(future), expected)
    # Without the history, the regressor's model is stored without its own
    # too, and the days after the history can still be predicted.
    json = model.to_json(include_history=False)
    assert '"history"' not in json
    loaded = Prophet.from_json(json)
    after = future["ds"] > "2020-03-10"
    pd.testing.assert_frame_equal(
        loaded.predict(future[after]), expected[after.to_numpy()].reset_index(drop=True)
    )
    with pytest.raises(RuntimeError, match="no training history"):
        loaded.predict(future)


@pytest.mark.parametrize("standardize", ["auto", True, False])
def test_regressor_scales_match_prophet(standardize):
    df = regressor_df().iloc[:70]
    # A count, with repeated values, and a binary flag.
    df["count"] = np.random.default_rng(0).poisson(1.0, len(df)).astype(float)
    df["flag"] = (np.arange(len(df)) % 3 == 0).astype(float)
    stan, native = prophet.Prophet(uncertainty_samples=0), Prophet(uncertainty_samples=0)
    for model in [stan, native]:
        for name in ["count", "flag"]:
            model.add_regressor(name, standardize=standardize)
        model.fit(df[["ds", "y", "count", "flag"]])
    scales = json.loads(native.to_json())["scales"]["regressors"]
    for name in ["count", "flag"]:
        assert scales[name]["mu"] == pytest.approx(stan.extra_regressors[name]["mu"]), name
        assert scales[name]["std"] == pytest.approx(stan.extra_regressors[name]["std"]), name

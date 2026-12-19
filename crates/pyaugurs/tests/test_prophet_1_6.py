"""Prophet 1.6 behaviour in augurs.Prophet, compared with the `prophet` package."""

import datetime

import numpy as np
import pytest

prophet = pytest.importorskip("prophet")
pd = pytest.importorskip("pandas")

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

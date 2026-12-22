"""Holidays in augurs.Prophet, compared with the `prophet` package."""

import numpy as np
import pytest

prophet = pytest.importorskip("prophet")
pd = pytest.importorskip("pandas")

from augurs import Prophet  # noqa: E402


def daily_df(start="2021-01-01", n=3 * 365):
    rng = np.random.default_rng(0)
    ds = pd.date_range(start, periods=n, freq="D")
    t = np.arange(n)
    y = 10 + 0.002 * t + np.sin(2 * np.pi * t / 7) + rng.normal(scale=0.1, size=n)
    return pd.DataFrame({"ds": ds, "y": y})


def holidays_df():
    christmas = pd.DataFrame(
        {
            "holiday": "christmas",
            "ds": pd.to_datetime(["2021-12-25", "2022-12-25", "2023-12-25", "2024-12-25"]),
            "lower_window": -1,
            "upper_window": 1,
            "prior_scale": 5.0,
        }
    )
    launch = pd.DataFrame(
        {
            "holiday": "launch",
            "ds": pd.to_datetime(["2022-06-01", "2023-06-01"]),
            "lower_window": 0,
            "upper_window": 2,
        }
    )
    return pd.concat([christmas, launch], ignore_index=True)


def with_effects(df, holidays):
    """Add each holiday's effect, which differs by day of its window, to `y`."""
    df = df.copy()
    for row in holidays.itertuples():
        for offset in range(int(row.lower_window), int(row.upper_window) + 1):
            on = df["ds"] == row.ds + pd.Timedelta(days=offset)
            df.loc[on, "y"] += 2 + offset
    return df


def assert_matches(native, stan, columns, atol):
    for col in columns:
        np.testing.assert_allclose(native[col], stan[col].to_numpy(), atol=atol, err_msg=col)


def test_holidays_match_prophet():
    holidays = holidays_df()
    df = with_effects(daily_df(), holidays)
    future = pd.DataFrame({"ds": pd.date_range("2023-12-01", "2024-12-31", freq="D")})
    stan_model = prophet.Prophet(holidays=holidays, uncertainty_samples=0).fit(df)
    stan = stan_model.predict(future)
    native = Prophet(holidays=holidays, uncertainty_samples=0).fit(df).predict(future)

    components = ["yhat", "trend", "christmas", "launch", "holidays", "additive_terms", "weekly", "yearly"]
    assert_matches(native, stan, components, atol=0.02)
    # The same columns as Prophet's.
    assert list(native.columns) == list(stan.columns)
    # Each day of the window has its own effect.
    on = native["ds"] == np.datetime64("2024-12-24")
    assert native["christmas"][on].item() == pytest.approx(1, abs=0.1)


def test_country_holidays_match_prophet():
    df = daily_df()
    # Each US holiday adds 2.
    us = prophet.make_holidays.make_holidays_df([2021, 2022, 2023], "US")
    df = with_effects(df, us.assign(lower_window=0, upper_window=0))
    future = pd.DataFrame({"ds": pd.date_range("2024-01-01", "2024-12-31", freq="D")})
    stan_model = prophet.Prophet(uncertainty_samples=0).add_country_holidays("US").fit(df)
    stan = stan_model.predict(future)
    model = Prophet(uncertainty_samples=0).add_country_holidays("US")
    assert model.country_holidays == "US"
    native = model.fit(df).predict(future)

    names = set(stan_model.train_holiday_names)
    assert names <= set(native)
    assert_matches(native, stan, ["yhat", "holidays", *names], atol=0.02)
    # Holidays are used for the years being predicted, then the training
    # years' come back.
    history = model.predict()
    on = history["ds"] == np.datetime64("2022-12-25")
    assert history["holidays"][on].item() == pytest.approx(2, abs=0.1)

    # And they survive serialization.
    loaded = Prophet.from_json(model.to_json())
    assert loaded.country_holidays == "US"
    np.testing.assert_allclose(loaded.predict(future)["yhat"], native["yhat"], rtol=1e-12)


def test_holiday_with_country_name():
    # A holiday of the same name as a country's adds to its dates, as in Prophet.
    extra = pd.DataFrame({"holiday": "Christmas Day", "ds": pd.to_datetime(["2022-12-27"])})
    df = daily_df()
    stan = prophet.Prophet(holidays=extra, uncertainty_samples=0).add_country_holidays("US").fit(df)
    native = Prophet(holidays=extra, uncertainty_samples=0).add_country_holidays("US").fit(df)
    future = pd.DataFrame({"ds": pd.date_range("2022-12-20", "2022-12-31", freq="D")})
    assert_matches(native.predict(future), stan.predict(future), ["yhat", "Christmas Day"], atol=0.02)


def test_holidays_from_dict():
    holidays = {"holiday": np.array(["a", "a"]), "ds": np.array(["2021-03-01", "2022-03-01"], dtype="datetime64[s]")}
    pred = Prophet(holidays=holidays, uncertainty_samples=0).fit(daily_df()).predict()
    assert "a" in pred and "holidays" in pred


@pytest.mark.parametrize(
    "holidays, match",
    [
        ({"ds": pd.to_datetime(["2021-03-01"])}, 'holidays must be a DataFrame with "ds" and "holiday"'),
        ({"holiday": [None], "ds": pd.to_datetime(["2021-03-01"])}, "Found a NaN"),
        ({"holiday": ["a"], "ds": pd.to_datetime(["2021-03-01"]), "lower_window": [0]}, "both lower_window"),
        ({"holiday": ["a"], "ds": pd.to_datetime(["2021-03-01"]), "lower_window": [1], "upper_window": [1]}, "lower_window should be <= 0"),
        ({"holiday": ["a"], "ds": pd.to_datetime(["2021-03-01"]), "lower_window": [0], "upper_window": [-1]}, "upper_window should be >= 0"),
        ({"holiday": ["a", "a"], "ds": pd.to_datetime(["2021-03-01", "2022-03-01"]), "prior_scale": [1.0, 2.0]}, "consistent prior scale"),
        ({"holiday": ["a"], "ds": pd.to_datetime(["2021-03-01"]), "prior_scale": [0.0]}, "Prior scale must be > 0"),
    ],
)
def test_invalid_holidays(holidays, match):
    with pytest.raises(ValueError, match=match):
        Prophet(holidays=pd.DataFrame(holidays))


def test_non_string_holiday_names():
    with pytest.raises(TypeError, match="holiday names must be strings"):
        Prophet(holidays=pd.DataFrame({"holiday": [1], "ds": pd.to_datetime(["2021-03-01"])}))


def one_holiday(name):
    return pd.DataFrame({"holiday": [name], "ds": pd.to_datetime(["2021-03-01"])})


@pytest.mark.parametrize(
    "build, match",
    [
        # `predict` returns components in columns of their names, so like
        # Prophet, reject names that would overwrite another column.
        (lambda: Prophet(holidays=one_holiday("yhat")), "Name 'yhat' is reserved."),
        (lambda: Prophet().add_regressor("trend_lower"), "Name 'trend_lower' is reserved."),
        (lambda: Prophet().add_seasonality("holidays", 30.5, 3), "Name 'holidays' is reserved."),
        (lambda: Prophet().add_regressor("a_delim_b"), "cannot contain"),
        (lambda: Prophet(holidays=one_holiday("a")).add_regressor("a"), "already used for a holiday"),
        (lambda: Prophet().add_seasonality("m", 30.5, 3).add_regressor("m"), "already used for a seasonality"),
        (lambda: Prophet().add_regressor("x").add_seasonality("x", 30.5, 3), "already used for an added regressor"),
        # A country's holidays, added before or after.
        (lambda: Prophet().add_country_holidays("US").add_regressor("Christmas Day"), "is a holiday name in US"),
        (lambda: Prophet().add_regressor("Christmas Day").add_country_holidays("US"), "already used for an added regressor"),
    ],
)
def test_invalid_names(build, match):
    with pytest.raises(ValueError, match=match):
        build()


def test_concurrent_predict_with_country_holidays():
    from concurrent.futures import ThreadPoolExecutor

    model = Prophet(uncertainty_samples=0).add_country_holidays("US").fit(daily_df())
    future = pd.DataFrame({"ds": pd.date_range("2024-01-01", "2024-12-31", freq="D")})
    expected = model.predict(future)["yhat"]
    with ThreadPoolExecutor(4) as pool:
        for pred in pool.map(lambda _: model.predict(future), range(16)):
            np.testing.assert_array_equal(pred["yhat"], expected)


def test_unfitted_round_trip_keeps_holidays():
    # The holidays given to the constructor survive, to combine with a
    # country's added after loading.
    df = daily_df()
    extra = pd.DataFrame({"holiday": "launch", "ds": pd.to_datetime(["2022-06-01"])})
    future = pd.DataFrame({"ds": pd.date_range("2024-01-01", "2024-12-31", freq="D")})
    loaded = Prophet.from_json(Prophet(holidays=extra, uncertainty_samples=0).to_json())
    native = loaded.add_country_holidays("US").fit(df).predict(future)
    direct = Prophet(holidays=extra, uncertainty_samples=0).add_country_holidays("US").fit(df).predict(future)
    assert "launch" in native
    np.testing.assert_allclose(native["yhat"], direct["yhat"], rtol=1e-12)


def test_country_holidays_errors():
    with pytest.raises(AttributeError, match="not currently supported"):
        Prophet().add_country_holidays("Atlantis")
    model = Prophet(uncertainty_samples=0).fit(daily_df())
    with pytest.raises(RuntimeError, match="prior to model fitting"):
        model.add_country_holidays("US")

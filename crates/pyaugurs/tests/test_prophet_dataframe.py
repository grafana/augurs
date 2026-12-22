"""augurs.Prophet returns a DataFrame like Prophet's when given one, and arrays otherwise."""

import subprocess
import sys

import numpy as np
import pytest

pd = pytest.importorskip("pandas")

from augurs import Prophet  # noqa: E402


def regressor_df(n=400):
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "ds": pd.date_range("2023-01-01", periods=n, freq="D"),
            "x": rng.normal(size=n),
            "z": rng.normal(size=n),
        }
    )
    df["y"] = 10 + 0.01 * np.arange(n) + df["x"] + 0.1 * df["z"] + rng.normal(scale=0.1, size=n)
    df["cap"] = 20.0
    df["floor"] = 0.0
    return df


@pytest.mark.parametrize(
    "opts",
    [{}, {"uncertainty_samples": 0}, {"growth": "logistic"}],
)
def test_forecast_matches_prophets(opts):
    prophet = pytest.importorskip("prophet")
    df = regressor_df()
    future = df.drop(columns="y")
    models = []
    for model in [prophet.Prophet(**opts), Prophet(**opts)]:
        model.add_regressor("x")
        model.add_regressor("z", mode="multiplicative")
        models.append(model.fit(df).predict(future))
    stan, native = models
    assert isinstance(native, pd.DataFrame)
    # The same columns, in the same order, including the regressors' totals.
    assert list(native.columns) == list(stan.columns)
    np.testing.assert_array_equal(native["ds"], stan["ds"])
    for col in ["yhat", "extra_regressors_additive", "extra_regressors_multiplicative"]:
        np.testing.assert_allclose(native[col], stan[col], atol=0.05, err_msg=col)


def test_unsorted_frames_keep_their_bounds():
    # Rows are sorted by date along with their cap and floor, so shuffled
    # frames give the same forecast, in date order, as in Prophet.
    df = regressor_df()[["ds", "y"]].copy()
    t = np.arange(len(df))
    df["cap"] = 20.0 + 0.02 * t
    df["floor"] = 0.01 * t
    future = df.drop(columns="y")
    order = np.random.default_rng(1).permutation(len(df))
    forecasts = [
        Prophet(growth="logistic", uncertainty_samples=0).fit(train).predict(test)
        for train, test in [(df, future), (df.iloc[order], future.iloc[order])]
    ]
    pd.testing.assert_frame_equal(*forecasts)


def test_arrays_in_arrays_out():
    df = {k: v.to_numpy() for k, v in regressor_df().items()}
    model = Prophet().fit(df)
    assert isinstance(model.predict(), dict)
    assert isinstance(model.predict({"ds": df["ds"]}), dict)


def test_predict_without_data_follows_fit():
    df = regressor_df()
    model = Prophet().fit(df)
    assert isinstance(model.predict(), pd.DataFrame)
    loaded = Prophet.from_json(model.to_json()).predict()
    assert isinstance(loaded, pd.DataFrame)
    # In the same order of columns.
    assert list(loaded.columns) == list(model.predict().columns)
    # Data given to `predict` decides.
    assert isinstance(model.predict({"ds": df["ds"].to_numpy()}), dict)


def test_doesnt_import_pandas():
    code = """
import sys
import numpy as np
from augurs import Prophet
ds = np.datetime64("2024-01-01", "s") + np.arange(100) * np.timedelta64(1, "D")
Prophet().fit({"ds": ds, "y": np.arange(100.0)}).predict()
assert "pandas" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_loaded_model_without_pandas():
    # A model fitted to a DataFrame forecasts in arrays where pandas is missing.
    model = Prophet().fit(regressor_df()[["ds", "y"]])
    code = f"""
import sys
sys.modules["pandas"] = None  # Makes `import pandas` fail.
from augurs import Prophet
assert isinstance(Prophet.from_json({model.to_json()!r}).predict(), dict)
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def history_with_gap():
    df = pd.DataFrame({"ds": pd.date_range("2024-01-01", periods=60, freq="D"), "y": np.arange(60.0)})
    # As in Prophet, a date without a value still counts as history.
    df.loc[59, "y"] = np.nan
    return df


@pytest.mark.parametrize(
    "kwargs",
    [
        {"periods": 3},
        {"periods": 3, "freq": "MS"},
        {"periods": 4, "freq": "6h", "include_history": False},
        {"periods": 2, "freq": "W"},
        {"periods": 2, "freq": None, "include_history": False},
        {"periods": 0},
    ],
)
def test_make_future_dataframe_matches_prophet(kwargs):
    prophet = pytest.importorskip("prophet")
    df = history_with_gap()
    stan = prophet.Prophet().fit(df)
    native = Prophet().fit(df)
    future = native.make_future_dataframe(**kwargs)
    assert isinstance(future, pd.DataFrame)
    np.testing.assert_array_equal(future["ds"], stan.make_future_dataframe(**kwargs)["ds"])
    np.testing.assert_array_equal(native.history_dates, stan.history_dates)
    assert native.history_dates.name == "ds"


def test_make_future_dataframe_from_arrays():
    df = {k: v.to_numpy() for k, v in history_with_gap().items()}
    model = Prophet().fit(df)
    assert model.history_dates.dtype == np.dtype("datetime64[s]")
    future = model.make_future_dataframe(2, freq="15min", include_history=False)
    np.testing.assert_array_equal(future["ds"], np.array(["2024-02-29T00:15", "2024-02-29T00:30"], dtype="datetime64[s]"))
    # Calendar frequencies use pandas, but still give arrays.
    future = model.make_future_dataframe(1, freq="MS", include_history=False)
    np.testing.assert_array_equal(future["ds"], np.array(["2024-03-01"], dtype="datetime64[s]"))


def test_make_future_dataframe_without_pandas():
    code = """
import sys
sys.modules["pandas"] = None  # Makes `import pandas` fail.
import numpy as np
import pytest
from augurs import Prophet
ds = np.datetime64("2024-01-01", "s") + np.arange(30) * np.timedelta64(1, "D")
model = Prophet().fit({"ds": ds, "y": np.arange(30.0)})
assert len(model.make_future_dataframe(5)["ds"]) == 35
with pytest.raises(ImportError, match="needs pandas for freq='MS'"):
    model.make_future_dataframe(1, freq="MS")
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_make_future_dataframe_errors():
    with pytest.raises(RuntimeError, match="Model has not been fit."):
        Prophet().make_future_dataframe(3)
    assert Prophet().history_dates is None
    model = Prophet().fit(history_with_gap())
    for periods in [-1, 1.5]:
        with pytest.raises(ValueError, match="periods must be a non-negative integer."):
            model.make_future_dataframe(periods)
    # A zero step goes to pandas, which rejects it, as with Prophet.
    arrays = Prophet().fit({k: v.to_numpy() for k, v in history_with_gap().items()})
    with pytest.raises(ValueError):
        arrays.make_future_dataframe(3, freq="0D")
    with pytest.raises(TypeError, match="make_future_dataframe"):
        model.make_future_dataframe(1, "D", True, "extra")
    loaded = Prophet.from_json(model.to_json(include_history=False))
    assert loaded.history_dates is None
    with pytest.raises(RuntimeError, match="loaded without its history"):
        loaded.make_future_dataframe(3)


def test_subsecond_dates_are_refused():
    # augurs works in whole seconds, so a fraction would be dropped, moving
    # the forecast to another date: refuse it instead.
    n = 60
    df = pd.DataFrame({"ds": pd.date_range("2024-01-01", periods=n, freq="s"), "y": 0.1 * np.arange(n)})
    model = Prophet(uncertainty_samples=0).fit(df)
    with pytest.raises(ValueError, match="fraction of a second"):
        model.make_future_dataframe(periods=4, freq="250ms", include_history=False)
    future = pd.DataFrame({"ds": df["ds"].iloc[-1] + pd.to_timedelta([250, 500], unit="ms")})
    with pytest.raises(ValueError, match="fraction of a second"):
        model.predict(future)
    with pytest.raises(ValueError, match="fraction of a second"):
        Prophet().fit(df.assign(ds=df["ds"] + pd.Timedelta(milliseconds=1)))
    # Whole seconds at a finer resolution are fine.
    ok = model.make_future_dataframe(periods=4, freq="2s", include_history=False)
    assert len(model.predict(ok)) == 4

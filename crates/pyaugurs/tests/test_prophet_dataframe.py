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

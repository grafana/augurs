import numpy as np
import pytest

from augurs import Prophet, optimize_prophet


def stan_inputs(n=200, noise=0.05):
    """Data and initial parameters for the Prophet Stan model, as Python Prophet builds them."""
    rng = np.random.default_rng(0)
    t = np.linspace(0, 1, n)
    X = np.column_stack([np.sin(2 * np.pi * 20 * t), np.cos(2 * np.pi * 20 * t)])
    signal = 0.5 + 0.3 * t + 0.1 * X[:, 0] - 0.05 * X[:, 1]
    y = signal + rng.normal(scale=noise, size=n)
    data = {
        "T": n,
        "S": 3,
        "K": 2,
        "tau": 0.05,
        "trend_indicator": 0,
        "y": y,
        "t": t,
        "cap": np.zeros(n),
        "t_change": np.array([0.25, 0.5, 0.75]),
        "s_a": np.array([1, 1]),
        "s_m": np.array([0, 0]),
        "X": X,
        "sigmas": [10.0, 10.0],
    }
    # Prophet initializes the trend through the first and last points.
    k = (y[-1] - y[0]) / (t[-1] - t[0])
    init = {
        "k": k,
        "m": y[0] - k * t[0],
        "delta": np.zeros(3),
        "beta": np.zeros(2),
        "sigma_obs": 1.0,
    }
    return init, data, signal


class TestOptimizeProphet:
    def test_recovers_signal(self):
        init, data, signal = stan_inputs()
        params = optimize_prophet(init, data)
        assert set(params) == {"k", "m", "sigma_obs", "delta", "beta", "trend"}
        assert params["delta"].shape == (3,)
        assert params["beta"].shape == (2,)
        assert params["trend"].shape == (200,)
        fitted = params["trend"] + data["X"] @ params["beta"]
        assert np.max(np.abs(fitted - signal)) < 0.02
        assert 0.03 < params["sigma_obs"] < 0.08

    def test_newton(self):
        init, data, signal = stan_inputs()
        params = optimize_prophet(init, data, algorithm="Newton")
        fitted = params["trend"] + data["X"] @ params["beta"]
        assert np.max(np.abs(fitted - signal)) < 0.02

    def test_newton_fallback(self):
        # With so little noise L-BFGS fails, as Stan's does, which is why
        # Prophet falls back to Newton.
        init, data, signal = stan_inputs(noise=0.01)
        with pytest.raises(RuntimeError, match="line search failed"):
            optimize_prophet(init, data)
        params = optimize_prophet(init, data, algorithm="newton")
        fitted = params["trend"] + data["X"] @ params["beta"]
        assert np.max(np.abs(fitted - signal)) < 0.01

    def test_accepts_lists(self):
        init, data, _ = stan_inputs()
        expected = optimize_prophet(init, data)
        data = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in data.items()}
        init = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in init.items()}
        params = optimize_prophet(init, data)
        np.testing.assert_array_equal(params["trend"], expected["trend"])

    def test_options(self):
        init, data, _ = stan_inputs()
        full = optimize_prophet(init, data)
        params = optimize_prophet(init, data, iter=1, init_alpha=1e-6, algorithm="LBFGS")
        assert not np.allclose(params["trend"], full["trend"])

    def test_unknown_option(self):
        init, data, _ = stan_inputs()
        with pytest.raises(TypeError, match="unexpected keyword argument 'seed'"):
            optimize_prophet(init, data, seed=1)

    def test_unknown_algorithm(self):
        init, data, _ = stan_inputs()
        with pytest.raises(ValueError, match="unknown algorithm"):
            optimize_prophet(init, data, algorithm="sgd")

    def test_missing_key(self):
        init, data, _ = stan_inputs()
        del data["tau"]
        with pytest.raises(KeyError, match="tau"):
            optimize_prophet(init, data)

    def test_invalid_data(self):
        init, data, _ = stan_inputs()
        data["y"] = data["y"][:10]
        with pytest.raises(RuntimeError, match="y has length 10"):
            optimize_prophet(init, data)

    def test_invalid_trend_indicator(self):
        init, data, _ = stan_inputs()
        data["trend_indicator"] = 3
        with pytest.raises(ValueError, match="trend_indicator"):
            optimize_prophet(init, data)


def daily_df(n=400):
    """A daily series with a trend, weekly seasonality and noise."""
    rng = np.random.default_rng(0)
    ds = np.datetime64("2024-01-01", "s") + np.arange(n) * np.timedelta64(1, "D")
    t = np.arange(n)
    y = 10 + 0.01 * t + 2 * np.sin(2 * np.pi * t / 7) + rng.normal(scale=0.1, size=n)
    return {"ds": ds, "y": y}


class TestProphet:
    def test_fit_predict(self):
        df = daily_df()
        model = Prophet(uncertainty_samples=200).fit(df)
        pred = model.predict({"ds": df["ds"]})
        bounded = ["yhat", "trend", "additive_terms", "multiplicative_terms", "weekly"]
        assert set(pred) == {"ds"} | {f"{c}{b}" for c in bounded for b in ["", "_lower", "_upper"]}
        assert pred["ds"].dtype == np.dtype("datetime64[s]")
        np.testing.assert_array_equal(pred["ds"], df["ds"])
        assert np.abs(pred["yhat"] - df["y"]).mean() < 0.15
        assert (pred["yhat_lower"] <= pred["yhat"]).all()
        assert (pred["yhat"] <= pred["yhat_upper"]).all()

    def test_predict_defaults_to_history(self):
        df = daily_df()
        model = Prophet(uncertainty_samples=0).fit(df)
        np.testing.assert_array_equal(model.predict()["yhat"], model.predict({"ds": df["ds"]})["yhat"])

    def test_integer_timestamps(self):
        df = daily_df()
        seconds = {"ds": df["ds"].astype("int64"), "y": df["y"]}
        a = Prophet(uncertainty_samples=0).fit(df).predict({"ds": df["ds"]})
        b = Prophet(uncertainty_samples=0).fit(seconds).predict({"ds": seconds["ds"]})
        np.testing.assert_array_equal(a["yhat"], b["yhat"])

    def test_no_uncertainty(self):
        pred = Prophet(uncertainty_samples=0).fit(daily_df()).predict()
        assert set(pred) == {"ds", "yhat", "trend", "additive_terms", "multiplicative_terms", "weekly"}

    def test_regressors_and_conditions(self):
        df = daily_df()
        days = np.arange(len(df["y"]))
        df["x"] = np.sin(days / 3)
        df["weekend"] = days % 7 >= 5
        df["y"] = df["y"] + 3 * df["x"]
        model = Prophet(uncertainty_samples=0)
        model.add_regressor("x").add_seasonality("weekend_daily", 1, 3, condition_name="weekend")
        model.fit(df)
        pred = model.predict({"ds": df["ds"], "x": df["x"], "weekend": df["weekend"]})
        assert np.abs(pred["yhat"] - df["y"]).mean() < 0.15
        with pytest.raises(ValueError, match="Regressor 'x' missing from dataframe"):
            model.predict({"ds": df["ds"], "weekend": df["weekend"]})

    def test_logistic_needs_cap(self):
        df = daily_df()
        with pytest.raises(ValueError):
            Prophet(growth="logistic").fit(df)
        df["cap"] = np.full(len(df["y"]), 20.0)
        model = Prophet(growth="logistic", uncertainty_samples=0).fit(df, init_alpha=1e-6)
        pred = model.predict({"ds": df["ds"], "cap": df["cap"]})
        assert (pred["yhat"] < 20).all()

    def test_json_round_trip(self):
        df = daily_df()
        model = Prophet(uncertainty_samples=0).add_seasonality("monthly", 30.5, 5)
        model.add_regressor("x")
        df["x"] = np.cos(np.arange(len(df["y"])) / 5)
        model.fit(df)
        future = {"ds": df["ds"], "x": df["x"]}
        expected = model.predict(future)["yhat"]

        restored = Prophet.from_json(model.to_json())
        np.testing.assert_allclose(restored.predict(future)["yhat"], expected, rtol=1e-12)
        np.testing.assert_allclose(restored.predict()["yhat"], expected, rtol=1e-12)

        small = model.to_json(include_history=False)
        assert len(small) < 5000
        restored = Prophet.from_json(small)
        np.testing.assert_allclose(restored.predict(future)["yhat"], expected, rtol=1e-12)
        with pytest.raises(RuntimeError, match="history"):
            restored.predict()

    def test_unfitted(self):
        with pytest.raises(RuntimeError, match="not been fit"):
            Prophet().predict({"ds": daily_df()["ds"]})
        restored = Prophet.from_json(Prophet(growth="flat").to_json())
        with pytest.raises(RuntimeError, match="not been fit"):
            restored.predict({"ds": daily_df()["ds"]})

    def test_options_default_when_none(self):
        df = daily_df()
        a = Prophet(uncertainty_samples=0, growth=None, weekly_seasonality=None).fit(df).predict()
        b = Prophet(uncertainty_samples=0).fit(df).predict()
        np.testing.assert_array_equal(a["yhat"], b["yhat"])

    def test_seasonality_options(self):
        df = daily_df()
        for value in ["auto", True, False, 0, 3]:
            Prophet(weekly_seasonality=value, uncertainty_samples=0).fit(df)
        off = Prophet(weekly_seasonality=0, uncertainty_samples=0).fit(df).predict()
        on = Prophet(weekly_seasonality=3, uncertainty_samples=0).fit(df).predict()
        assert np.abs(off["yhat"] - df["y"]).mean() > np.abs(on["yhat"] - df["y"]).mean()

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"growth": "exponential"},
            {"scaling": "zscore"},
            {"seasonality_mode": "both"},
            {"weekly_seasonality": "sometimes"},
            {"interval_width": -1.0},
            {"changepoint_prior_scale": 0.0},
        ],
    )
    def test_invalid_options(self, kwargs):
        with pytest.raises(ValueError):
            Prophet(**kwargs)

    def test_unknown_options(self):
        with pytest.raises(TypeError, match="unexpected keyword argument 'stan_backend'"):
            Prophet(stan_backend="CMDSTANPY")
        with pytest.raises(TypeError, match="fit\\(\\) got an unexpected keyword argument 'iters'"):
            Prophet().fit(daily_df(), iters=10)

    def test_invalid_seasonality(self):
        model = Prophet()
        with pytest.raises(ValueError):
            model.add_seasonality("monthly", 30.5, 0)
        model.add_seasonality("monthly", 30.5, 5)
        with pytest.raises(ValueError):
            model.add_seasonality("monthly", 30.5, 5)

    def test_invalid_timestamps(self):
        with pytest.raises(ValueError, match="timestamps"):
            Prophet().fit({"ds": np.linspace(0, 1, 10), "y": np.ones(10)})

    def test_missing_timestamps(self):
        df = daily_df(10)
        df["ds"][3] = np.datetime64("NaT", "s")
        with pytest.raises(ValueError, match="NaT"):
            Prophet().fit(df)

    def test_changepoint_range(self):
        with pytest.raises(ValueError, match="changepoint range"):
            Prophet(changepoint_range=1.5).fit(daily_df())
        # Too small to leave room for any changepoints, so these fit without them.
        flat = Prophet(n_changepoints=0, uncertainty_samples=0).fit(daily_df()).predict()
        for changepoint_range in [0, 0.001]:
            model = Prophet(changepoint_range=changepoint_range, uncertainty_samples=0)
            np.testing.assert_array_equal(model.fit(daily_df()).predict()["yhat"], flat["yhat"])

    def test_fit_once(self):
        df = daily_df()
        model = Prophet(weekly_seasonality=3, uncertainty_samples=0).fit(df)
        with pytest.raises(RuntimeError, match="only be fit once"):
            model.fit(df)
        with pytest.raises(RuntimeError, match="only be fit once"):
            Prophet.from_json(model.to_json()).fit(df)

    def test_invalid_json(self):
        with pytest.raises(ValueError, match="invalid Prophet model JSON"):
            Prophet.from_json("{}")

    def test_pandas(self):
        pd = pytest.importorskip("pandas")
        df = pd.DataFrame(daily_df())
        df["ds"] = pd.to_datetime(df["ds"])
        model = Prophet(uncertainty_samples=0).fit(df)
        pred = pd.DataFrame(model.predict(df[["ds"]]))
        np.testing.assert_array_equal(pred["yhat"], model.predict()["yhat"])
        with pytest.raises(ValueError, match="timezone"):
            model.predict(pd.DataFrame({"ds": df["ds"].dt.tz_localize("UTC")}))

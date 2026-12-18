import numpy as np
import pytest

from augurs import optimize_prophet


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

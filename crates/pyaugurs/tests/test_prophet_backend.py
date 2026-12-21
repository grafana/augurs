"""Tests for using augurs as a Stan backend for the `prophet` package."""

import logging
import pickle

import numpy as np
import pytest

prophet = pytest.importorskip("prophet")
pd = pytest.importorskip("pandas")

from prophet.diagnostics import cross_validation  # noqa: E402

from augurs import Prophet, ProphetBackend, register_prophet_backend  # noqa: E402
from test_prophet import stan_inputs  # noqa: E402


def daily_df(n=300):
    rng = np.random.default_rng(0)
    t = np.arange(n)
    y = 10 + 0.01 * t + 2 * np.sin(2 * np.pi * t / 7) + rng.normal(scale=0.1, size=n)
    return pd.DataFrame({"ds": pd.date_range("2024-01-01", periods=n, freq="D"), "y": y})


def augurs_prophet(**kwargs):
    m = prophet.Prophet(**kwargs)
    m.stan_backend = ProphetBackend()
    return m


def test_matches_cmdstanpy():
    df = daily_df()
    future = pd.DataFrame({"ds": pd.date_range(df["ds"].iloc[-1], periods=60, freq="D")})
    stan = prophet.Prophet(uncertainty_samples=0).fit(df).predict(future)
    native = augurs_prophet(uncertainty_samples=0).fit(df).predict(future)
    np.testing.assert_allclose(native["yhat"], stan["yhat"], atol=0.01)


def test_fit_returns_rows():
    init, data, _ = stan_inputs()
    params = ProphetBackend().fit(init, data)
    assert {k: v.shape for k, v in params.items()} == {
        "k": (1, 1),
        "m": (1, 1),
        "sigma_obs": (1, 1),
        "delta": (1, 3),
        "beta": (1, 2),
        "trend": (1, 200),
    }


def test_by_name():
    register_prophet_backend()
    m = prophet.Prophet(stan_backend="AUGURS")
    assert isinstance(m.stan_backend, ProphetBackend)
    # Prophet's own backends still work.
    assert type(prophet.Prophet(stan_backend="CMDSTANPY").stan_backend).__name__ == "CmdStanPyBackend"


def test_leaves_builtin_augurs_backend_alone(monkeypatch):
    # A prophet with its own AUGURS backend needs no registering.
    from enum import Enum

    import prophet.models

    class Backends(Enum):
        CMDSTANPY = 1
        AUGURS = 2

        @staticmethod
        def get_backend_class(name):
            return name

    monkeypatch.setattr(prophet.models, "StanBackendEnum", Backends)
    register_prophet_backend()
    assert not hasattr(Backends.get_backend_class, "__augurs__")


def test_cross_validation():
    # cross_validation refits copies of the model, which find the backend by name.
    m = augurs_prophet(uncertainty_samples=0).fit(daily_df())
    cv = cross_validation(m, horizon="14 days", period="60 days", initial="200 days")
    assert len(cv) > 0
    assert np.abs(cv["yhat"] - cv["y"]).mean() < 0.5


def test_newton_fallback(caplog):
    init, data, signal = stan_inputs(noise=0.01)
    with caplog.at_level(logging.WARNING, logger="prophet.models"):
        params = ProphetBackend().fit(init, data)
    assert "Falling back to Newton" in caplog.text
    fitted = params["trend"][0] + data["X"] @ params["beta"][0]
    assert np.max(np.abs(fitted - signal)) < 0.01

    backend = ProphetBackend()
    backend.set_options(newton_fallback=False)
    assert not backend.newton_fallback
    with pytest.raises(RuntimeError, match="line search failed"):
        backend.fit(init, data)


def test_short_series_uses_newton():
    # Like Prophet's backends, use Newton below 100 points and L-BFGS above.
    for n, algorithm in [(50, "Newton"), (200, "LBFGS")]:
        init, data, _ = stan_inputs(n=n)
        backend = ProphetBackend()
        np.testing.assert_array_equal(
            backend.fit(init, data)["trend"],
            backend.fit(init, data, algorithm=algorithm)["trend"],
        )


def test_prophet_fits_with_the_same_defaults():
    # augurs.Prophet uses Newton below 100 points too, so it fits this short
    # series as Prophet does with this backend.
    df = daily_df(70)
    stan = augurs_prophet(uncertainty_samples=0).fit(df).predict(df)
    native = Prophet(uncertainty_samples=0).fit(df).predict(df)
    np.testing.assert_allclose(native["yhat"], stan["yhat"], atol=1e-6)
    # Above 100 points it uses L-BFGS, as an explicit algorithm shows.
    df = daily_df(200)
    default = Prophet(uncertainty_samples=0).fit(df).predict(df)
    lbfgs = Prophet(uncertainty_samples=0).fit(df, algorithm="LBFGS").predict(df)
    np.testing.assert_array_equal(default["yhat"], lbfgs["yhat"])
    # None, as the stub allows, means the default too.
    unset = Prophet(uncertainty_samples=0).fit(df, algorithm=None, iter=None).predict(df)
    np.testing.assert_array_equal(default["yhat"], unset["yhat"])


def test_prophet_newton_fallback(caplog):
    # L-BFGS fails on this almost noiseless series, as on stan_inputs', so
    # augurs.Prophet falls back to Newton as Prophet does.
    t = np.linspace(0, 1, 200)
    noise = np.random.default_rng(0).normal(scale=0.01, size=len(t))
    y = 0.5 + 0.3 * t + 0.1 * np.sin(2 * np.pi * 20 * t) - 0.05 * np.cos(2 * np.pi * 20 * t) + noise
    df = pd.DataFrame({"ds": pd.date_range("2020-01-01", periods=len(t), freq="D"), "y": y})

    def model():
        m = Prophet(uncertainty_samples=0, yearly_seasonality=False, weekly_seasonality=False, n_changepoints=3)
        return m.add_seasonality("cycle", period=199 / 20, fourier_order=1)

    with caplog.at_level(logging.WARNING, logger="prophet.models"):
        fitted = model().fit(df)
    assert "Falling back to Newton" in caplog.text
    assert np.abs(fitted.predict(df)["yhat"] - y).max() < 0.05
    # Newton is what it fell back to.
    np.testing.assert_array_equal(
        fitted.predict(df)["yhat"], model().fit(df, algorithm="Newton").predict(df)["yhat"]
    )


def test_custom_inits():
    init, data, _ = stan_inputs()
    backend = ProphetBackend()
    expected = backend.fit(init, data)
    # Invalid custom values are replaced by the defaults.
    custom = {"k": "nope", "delta": np.zeros(7)}
    np.testing.assert_allclose(backend.fit(init, data, init=custom)["trend"], expected["trend"])
    np.testing.assert_allclose(backend.fit(init, data, init={"delta": [[0], [1, 2]]})["trend"], expected["trend"])
    # As in Prophet 1.6, values may be lists, and only some may be given.
    # One iteration leaves the result close enough to the start to tell.
    delta = np.full_like(init["delta"], 0.5)
    from_list = backend.fit(init, data, init={"delta": delta.tolist()}, iter=1)["delta"]
    np.testing.assert_array_equal(from_list, backend.fit(init, data, init={"delta": delta}, iter=1)["delta"])
    assert not np.allclose(from_list, backend.fit(init, data, iter=1)["delta"])
    # `inits` is used as given.
    bad = dict(init, delta=np.zeros(7))
    with pytest.raises(RuntimeError):
        backend.fit(init, data, inits=bad)


def test_ignores_cmdstanpy_options():
    init, data, _ = stan_inputs()
    backend = ProphetBackend()
    np.testing.assert_array_equal(
        backend.fit(init, data, seed=1, show_console=True, refresh=10)["trend"],
        backend.fit(init, data)["trend"],
    )
    with pytest.raises(TypeError, match="unexpected keyword argument 'require_converged'"):
        backend.fit(init, data, require_converged=False)


def test_unknown_option():
    with pytest.raises(ValueError, match="Unknown option seed"):
        ProphetBackend().set_options(seed=1)


def test_mcmc_matches_cmdstanpy():
    # The same posterior, up to Monte Carlo error.
    df = daily_df()
    future = pd.DataFrame({"ds": pd.date_range(df["ds"].iloc[0], periods=330, freq="D")})
    stan = prophet.Prophet(mcmc_samples=300).fit(df, seed=1, show_progress=False)
    native = augurs_prophet(mcmc_samples=300).fit(df, seed=1, show_progress=False)
    for name in ["k", "m", "sigma_obs"]:
        a, b = native.params[name], stan.params[name]
        assert a.shape == b.shape == (600,)
        assert abs(a.mean() - b.mean()) < 0.5 * b.std(), name
        assert 0.7 < a.std() / b.std() < 1.4, name
    for name in ["delta", "beta"]:
        assert native.params[name].shape == stan.params[name].shape
    y_range = df["y"].max() - df["y"].min()
    a, b = native.predict(future), stan.predict(future)
    for col in ["yhat", "yhat_lower", "yhat_upper", "trend_lower", "weekly_lower"]:
        np.testing.assert_allclose(a[col], b[col], atol=0.05 * y_range, err_msg=col)


def test_sampling_options(caplog):
    init, data, _ = stan_inputs()
    backend = ProphetBackend()
    draws = backend.sampling(init, data, 100, chains=2, seed=3, show_progress=False)
    assert draws["k"].shape == draws["sigma_obs"].shape == (100,)
    assert draws["delta"].shape == (100, 3)
    assert draws["beta"].shape == (100, 2)
    # The same seed gives the same draws.
    again = backend.sampling(init, data, 100, chains=2, seed=3)
    np.testing.assert_array_equal(again["delta"], draws["delta"])
    # Like Prophet, `iter_warmup` defaults to half the samples, and `iter_sampling` is set from them.
    longer = backend.sampling(init, data, 100, chains=1, iter_warmup=200, iter_sampling=10)
    assert longer["k"].shape == (50,)
    with pytest.raises(TypeError, match="thin"):
        backend.sampling(init, data, 100, thin=2)
    # A max tree depth of 1 stops most trajectories early, which is warned of.
    with caplog.at_level(logging.WARNING, logger="augurs"):
        backend.sampling(init, data, 100, chains=1, max_treedepth=1)
    assert "maximum tree depth" in caplog.text


def test_sampling_starts_from_given_inits():
    # Chains on a logistic trend with additive features start from different
    # points, unless initial values are given. A draw after no warmup is
    # close to where its chain started.
    init, data, _ = stan_inputs()
    data = dict(data, trend_indicator=1, cap=np.full(data["T"], 1.5))
    init = dict(init, k=1.0, m=0.2)

    def first_k(**kwargs):
        return ProphetBackend().sampling(init, data, 2, chains=4, iter_warmup=0, seed=1, **kwargs)["k"]

    assert np.ptp(first_k()) > 1
    for given in [{"inits": init}, {"init": {"k": 1.0, "m": 0.2}}]:
        np.testing.assert_allclose(first_k(**given), 1.0, atol=0.2)
    assert np.ptp(first_k(inits=init, disperse_starts=True)) > 1


def test_pickle():
    backend = pickle.loads(pickle.dumps(ProphetBackend(newton_fallback=False)))
    assert not backend.newton_fallback
    m = pickle.loads(pickle.dumps(augurs_prophet(uncertainty_samples=0).fit(daily_df())))
    assert isinstance(m.stan_backend, ProphetBackend)
    assert len(m.predict(m.history[["ds"]])) == 300

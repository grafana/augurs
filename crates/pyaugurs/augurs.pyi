import abc
from typing import TYPE_CHECKING, Any, Literal, Mapping, Optional, Sequence, overload

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    import pandas as pd

class TrendModel(abc.ABC):
    def fit(self, y: npt.NDArray[np.float64]) -> None:
        """
        Fit the trend model to the given time series.

        :param y: the time series to fit the model to.
        """

    def predict(self, horizon: int, level: float | None) -> Forecast:
        """
        Predict the next `horizon` values, optionally including prediction intervals
        at the given level.

        If provided, `level` must be between 0 and 1.

        :param level: the level at which to compute prediction intervals, if any. Must be
                      between 0 and 1.
        :return: a `Forecast` instance containing the predictions.
        """

    def predict_in_sample(self, level: float | None) -> Forecast:
        """
        Predict the next `horizon` values, optionally including prediction intervals
        at the given level.

        If provided, `level` must be between 0 and 1.

        :param level: the level at which to compute prediction intervals, if any. Must be
                      between 0 and 1.
        :return: a `Forecast` instance containing the predictions.
        """

class Forecast:
    def __init__(
        self,
        point: npt.NDArray[np.float64],
        level: float | None = None,
        lower: npt.NDArray[np.float64] | None = None,
        upper: npt.NDArray[np.float64] | None = None,
    ) -> None: ...
    def point(self) -> npt.NDArray[np.float64]: ...
    def lower(self) -> npt.NDArray[np.float64] | None: ...
    def upper(self) -> npt.NDArray[np.float64] | None: ...

class MSTL:
    @classmethod
    def ets(cls, periods: Sequence[int]) -> "MSTL": ...
    @classmethod
    def custom_trend(
        cls, periods: Sequence[int], trend_model: TrendModel
    ) -> "MSTL": ...
    def fit(self, y: npt.NDArray[np.float64]) -> None: ...
    def predict(self, horizon: int, level: float | None) -> Forecast: ...
    def predict_in_sample(self, level: float | None) -> Forecast: ...

class AutoETS:
    def __init__(self, season_length: int, spec: str) -> None: ...
    def fit(self, y: npt.NDArray[np.float64]) -> None: ...
    def predict(self, horizon: int, level: float | None) -> Forecast: ...
    def predict_in_sample(self, level: float | None) -> Forecast: ...

def seasonalities(
    y: npt.NDArray[np.float64],
    min_period: Optional[int] = None,
    max_period: Optional[int] = None,
    threshold: Optional[float] = None,
) -> npt.NDArray[np.uint64]: ...

def optimize_prophet(
    init: Mapping[str, Any],
    data: Mapping[str, Any],
    *,
    algorithm: str = "LBFGS",
    iter: int = 2000,
    init_alpha: float = 0.001,
    tol_obj: float = 1e-12,
    tol_rel_obj: float = 1e4,
    tol_grad: float = 1e-8,
    tol_rel_grad: float = 1e7,
    tol_param: float = 1e-8,
    history_size: int | None = None,
    split_delta: bool | None = None,
    jacobian: bool = False,
) -> dict[str, Any]:
    """
    Find the maximum likelihood estimate of the Prophet model's parameters.

    Takes the same arguments as the `fit` method of a Python Prophet Stan
    backend (`prophet.models.IStanBackend`). Returns the optimized `k`, `m`
    and `sigma_obs` as floats, and `delta`, `beta` and `trend` as arrays.
    """

class ProphetBackend:
    """
    A Stan backend for the `prophet` package that fits models with augurs'
    native optimizer instead of Stan.

    Assign it to a model before fitting (`m.stan_backend = ProphetBackend()`).
    It fits like Prophet's CmdStanPy backend: Newton for fewer than 100
    points, otherwise L-BFGS, with `iter=10000`, falling back to Newton if
    L-BFGS fails and `newton_fallback` is set. The exception is a logistic
    trend with at least 10,000 points, where L-BFGS keeps a longer history
    than Stan's and splits the changepoints' rate adjustments, unless
    `history_size` and `split_delta` say otherwise. With `mcmc_samples`, it
    samples with augurs' port of Stan's No-U-Turn sampler. Creating one
    calls `register_prophet_backend`.
    """

    newton_fallback: bool
    stan_fit: None

    def __init__(self, newton_fallback: bool = True) -> None: ...
    @staticmethod
    def get_type() -> str:
        """The name the `prophet` package knows this backend by: `"AUGURS"`."""

    def load_model(self) -> None: ...
    def set_options(self, **options: Any) -> None:
        """Set `newton_fallback`. Raises `ValueError` for any other option."""

    def cleanup(self) -> None: ...
    def fit(
        self, stan_init: Mapping[str, Any], stan_data: Mapping[str, Any], **kwargs: Any
    ) -> dict[str, npt.NDArray[np.float64]]:
        """
        Fit the model's parameters. Takes the keyword arguments of
        `optimize_prophet`, plus `init` (custom initial values, used where
        they're valid) and `inits` (initial values used as given), and ignores
        CmdStanPy's options that don't change the estimate, such as `seed`. Returns
        `k`, `m`, `sigma_obs`, `delta`, `beta` and `trend` as arrays with one row.
        """

    def sampling(
        self,
        stan_init: Mapping[str, Any],
        stan_data: Mapping[str, Any],
        samples: int,
        **kwargs: Any,
    ) -> dict[str, npt.NDArray[np.float64]]:
        """
        Sample the model's parameters with MCMC, like the CmdStanPy backend: 4
        chains of `samples // 2` warmup and `samples // 2` sampling
        iterations, starting from `inits` or `init` if given and otherwise
        from `stan_init`. For a logistic trend with only additive features,
        whose chains can settle in modes much poorer than the best, it starts
        them from different points without `inits` or `init`, unless
        `disperse_starts=False`, and unless `rescue_chains=False` moves any
        chain far behind the best early in warmup to the best's position.
        Takes CmdStanPy's `chains`, `iter_warmup`, `seed`, `adapt_delta`,
        `max_treedepth`, `inits` and `init`, and `disperse_starts` and
        `rescue_chains`, ignores CmdStanPy's options that only affect how it
        runs, such as `show_progress`, and raises `TypeError` for others, such
        as `thin`. Returns `k`, `m` and `sigma_obs` with a value per draw, and
        `delta` and `beta` with a row per draw. Logs a warning on the
        `augurs` logger if draws diverged or hit the maximum tree depth, or
        if chains were moved.
        """

def register_prophet_backend() -> None:
    """
    Let the `prophet` package find `ProphetBackend` by its name, `"AUGURS"`.

    Afterwards `Prophet(stan_backend="AUGURS")` works, and so do
    `cross_validation` and regressor models, which recreate the model by
    backend name. Raises `ImportError` if `prophet` isn't installed.
    """

class Prophet:
    """
    A Prophet forecasting model, fitted with augurs' native optimizer instead of Stan.

    Takes the keyword arguments of `prophet.Prophet`, apart from
    `stan_backend`. An argument left out or `None` takes
    Prophet's default. `holidays` is a table like Prophet's: `holiday` and
    `ds` columns, and optionally `lower_window` and `upper_window` (both or
    neither) and `prior_scale`.

    `fit` and `predict` take a table of columns, such as a pandas DataFrame or
    a dict of arrays: `ds` holds the timestamps, as `datetime64` values without
    a timezone or integer seconds since the Unix epoch; `y` the values; `cap`
    and `floor` the logistic growth bounds; and there is a column for each
    regressor and each condition of a conditional seasonality.
    """

    def __init__(
        self,
        *,
        growth: Literal["linear", "logistic", "flat"] | None = None,
        changepoints: npt.ArrayLike | None = None,
        n_changepoints: int | None = None,
        changepoint_range: float | tuple[Any, Any] | None = None,
        yearly_seasonality: Literal["auto"] | bool | int | None = None,
        weekly_seasonality: Literal["auto"] | bool | int | None = None,
        daily_seasonality: Literal["auto"] | bool | int | None = None,
        seasonality_mode: Literal["additive", "multiplicative"] | None = None,
        seasonality_prior_scale: float | None = None,
        holidays: Mapping[str, npt.ArrayLike] | None = None,
        holidays_prior_scale: float | None = None,
        changepoint_prior_scale: float | None = None,
        holidays_mode: Literal["additive", "multiplicative"] | None = None,
        interval_width: float | None = None,
        uncertainty_samples: int | None = None,
        mcmc_samples: int | None = None,
        scaling: Literal["absmax", "minmax"] | None = None,
    ) -> None: ...
    def add_seasonality(
        self,
        name: str,
        period: float,
        fourier_order: int,
        prior_scale: float | None = None,
        mode: Literal["additive", "multiplicative"] | None = None,
        condition_name: str | None = None,
    ) -> Prophet:
        """
        Add a seasonal component with the given period, in days, and number of
        Fourier terms. With `condition_name`, it only applies where that
        boolean column is true.
        """

    def add_country_holidays(self, country_name: str) -> Prophet:
        """
        Add the holidays of a country, such as `'US'`, from the `holidays`
        package, which must be installed. Like Prophet, the model uses the
        country's holidays in the years of the data it fits or predicts.
        Raises `RuntimeError` once the model has been fitted.
        """

    @property
    def country_holidays(self) -> str | None:
        """The country given to `add_country_holidays`, if any."""

    def add_regressor(
        self,
        name: str,
        prior_scale: float | None = None,
        standardize: Literal["auto"] | bool | None = None,
        mode: Literal["additive", "multiplicative"] | None = None,
        regressor_predictor: bool | dict[str, Any] | None = None,
    ) -> Prophet:
        """
        Add an extra regressor, whose values the training and prediction data
        must have in a column of the same name.

        With `regressor_predictor`, `True` or a dict of `Prophet` options, as
        in Prophet 1.6, the regressor is forecast by its own model, fitted
        with this one. Prediction data can then leave its column out: after
        the history its values are the forecast's, replacing any given, and
        the forecast's uncertainty widens the intervals; before, they are
        the training data's.
        """

    def fit(
        self,
        df: pd.DataFrame | Mapping[str, npt.ArrayLike],
        *,
        algorithm: Literal["LBFGS", "Newton", "BFGS"] | None = None,
        iter: int = 10_000,
        init_alpha: float = 0.001,
        tol_obj: float = 1e-12,
        tol_rel_obj: float = 1e4,
        tol_grad: float = 1e-8,
        tol_rel_grad: float = 1e7,
        tol_param: float = 1e-8,
        history_size: int | None = None,
        split_delta: bool | None = None,
        jacobian: bool = False,
        chains: int = 4,
        iter_warmup: int | None = None,
        seed: int | None = None,
        adapt_delta: float = 0.8,
        max_treedepth: int = 10,
        disperse_starts: bool = True,
        rescue_chains: bool = True,
    ) -> Prophet:
        """
        Fit the model to historical data.

        Without `mcmc_samples`, this optimizes, with the optimizer options of
        `optimize_prophet` but the defaults of Prophet's CmdStanPy backend:
        Newton for fewer than 100 points and otherwise L-BFGS, `iter=10000`,
        and Newton again, with a warning, if L-BFGS fails. With
        `mcmc_samples`, as in Prophet, it samples
        with MCMC instead: `chains` chains, each of `iter_warmup` (by default
        `mcmc_samples // 2`) warmup iterations and `mcmc_samples // 2` draws.
        `seed` makes the draws reproducible, and raising `adapt_delta` or
        `max_treedepth` can help if the `augurs` logger warns of divergences
        or of draws that hit the maximum tree depth. `disperse_starts` and
        `rescue_chains` are as for `ProphetBackend.sampling`.

        Raises `RuntimeError` if the optimization or sampling fails.
        """

    @overload
    def predict(self, df: pd.DataFrame) -> pd.DataFrame: ...
    @overload
    def predict(self, df: Mapping[str, npt.ArrayLike]) -> dict[str, npt.NDArray[Any]]: ...
    @overload
    def predict(self, df: None = None) -> dict[str, npt.NDArray[Any]] | pd.DataFrame: ...
    def predict(
        self, df: pd.DataFrame | Mapping[str, npt.ArrayLike] | None = None
    ) -> dict[str, npt.NDArray[Any]] | pd.DataFrame:
        """
        Predict for the dates in `df`, or the training data if it's left out.

        Returns Prophet's forecast columns, in its order: `ds` as
        `datetime64[s]`; `yhat` and `trend`; `cap` and `floor` if given; and
        `additive_terms`, `multiplicative_terms`, each seasonality, holiday
        and regressor, `holidays` for all the holidays, and
        `extra_regressors_additive` and `extra_regressors_multiplicative` for
        the regressors of each mode. Unless `uncertainty_samples` is 0, each
        has `_lower` and `_upper` bounds.

        The forecast is a pandas DataFrame, like Prophet's, if `df` is one,
        or if `df` is left out and `fit` was given one. Otherwise it is a dict
        of numpy arrays, so augurs never needs pandas itself.
        """

    @property
    def history_dates(self) -> pd.Series | npt.NDArray[np.datetime64] | None:
        """
        The dates of the training data, sorted and each once, including those
        without a value, as in Prophet: a pandas Series named `ds` if `fit`
        was given a DataFrame, and otherwise a `datetime64[s]` array. `None`
        if the model hasn't been fitted, or was loaded without its history.
        """

    def make_future_dataframe(
        self, periods: int, freq: str | None = "D", include_history: bool = True
    ) -> pd.DataFrame | dict[str, npt.NDArray[np.datetime64]]:
        """
        Make a table of the dates to forecast, as Prophet does: `periods`
        dates after the last training date, `freq` apart, after the training
        dates if `include_history`.

        `freq` is a pandas frequency, or `None` to infer it from the training
        dates. Without pandas, only fixed frequencies, such as `"D"`, `"h"` or
        `"15min"`, work. Returns a DataFrame with a `ds` column if `fit` was
        given a DataFrame, and otherwise a dict with a `ds` array.

        Raises `RuntimeError` if the model hasn't been fitted, or was loaded
        without its history.
        """

    def to_json(self, include_history: bool = True) -> str:
        """
        Serialize the model to JSON. Without its history, the JSON is much
        smaller, and the model can still predict for given dates.
        """

    @staticmethod
    def from_json(json: str) -> Prophet:
        """Load a model serialized with `to_json`."""

DistanceFn = Literal["euclidean"] | Literal["manhattan"]

class Dtw:
    """
    Dynamic Time Warping (DTW) distance calculations.
    """

    def __init__(
        self, window: int = 3, distance_fn: DistanceFn = "euclidean"
    ) -> None: ...
    def distance(
        self,
        a: npt.NDArray[np.float64],
        b: npt.NDArray[np.float64],
    ) -> float: ...
    """
    Compute the distance between two time series using DTW.
    """
    def distance_matrix(
        self, series: list[npt.NDArray[np.float64]]
    ) -> npt.NDArray[np.float64]: ...
    """
    Compute the pairwise distance matrix between a list of time series using DTW.
    """

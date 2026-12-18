import abc
from typing import Any, Literal, Mapping, Optional, Sequence

import numpy as np
import numpy.typing as npt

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
    history_size: int = 5,
    jacobian: bool = False,
) -> dict[str, Any]:
    """
    Find the maximum likelihood estimate of the Prophet model's parameters.

    Takes the same arguments as the `fit` method of a Python Prophet Stan
    backend (`prophet.models.IStanBackend`). Returns the optimized `k`, `m`
    and `sigma_obs` as floats, and `delta`, `beta` and `trend` as arrays.
    """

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

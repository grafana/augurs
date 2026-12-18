# Python bindings to the augurs time series framework

## Installation

Wheels are provided on PyPI for all major platforms. Just run:

```shell
$ pip install augurs
```

You'll probably want numpy as well:

```shell
$ pip install numpy
```

## Usage

### Multiple Seasonal Trend Decomposition with LOESS (MSTL) models

```python
import augurs as aug
import numpy as np

y = np.array([1.5, 3.0, 2.5, 4.2, 2.7, 1.9, 1.0, 1.2, 0.8])
periods = [3, 4]
# Use an AutoETS trend forecaster
model = aug.MSTL.ets(periods)
model.fit(y)
out_of_sample = model.predict(10, level=0.95)
print(out_of_sample.point())
print(out_of_sample.lower())
in_sample = model.predict_in_sample(level=0.95)

# Or use your own forecaster
class CustomForecaster:
    """See docs for more details on how to implement this."""    
    def fit(self, y: np.ndarray):
        pass
    def predict(self, horizon: int, level: float | None) -> aug.Forecast:
        return aug.Forecast(point=np.array([5.0, 6.0, 7.0]))
    def predict_in_sample(self, level: float | None) -> aug.Forecast:
        return aug.Forecast(point=y)
    ...

model = aug.MSTL.custom_trend(periods, aug.TrendModel(CustomForecaster()))
model.fit(y)
model.predict(10, level=0.95)
model.predict_in_sample(level=0.95)
```

### Exponential smoothing models

```python
import augurs as aug
import numpy as np

y = np.array([1.5, 3.0, 2.5, 4.2, 2.7, 1.9, 1.0, 1.2, 0.8])
model = aug.AutoETS(3, "ZZN")
model.fit(y)
model.predict(10, level=0.95)
```

### Dynamic Time Warping

```python
import augurs as aug

a = np.array([1.0, 2.0, 3.0])
b = np.array([4.0, 5.0, 6.0])
dtw = aug.Dtw()
dist = dtw.distance(a, b)
dist_matrix = dtw.distance_matrix([a, b])
```

### Fitting Python Prophet models without Stan

`optimize_prophet` finds the same point estimates as the Stan optimizer used by
the [`prophet`](https://pypi.org/project/prophet/) package, much faster. It takes
the same arguments as a Prophet Stan backend's `fit` method, so you can use it
as one (sampling isn't supported, so `mcmc_samples` must be 0):

```python
import numpy as np
from prophet import Prophet
from prophet.models import IStanBackend

import augurs as aug


class AugursBackend(IStanBackend):
    @staticmethod
    def get_type():
        return "AUGURS"

    def load_model(self):
        return None

    def fit(self, stan_init, stan_data, **kwargs):
        # Like Prophet's CmdStanPy backend: Newton for short series, otherwise
        # L-BFGS, falling back to Newton if L-BFGS fails.
        kwargs.setdefault("algorithm", "Newton" if stan_data["T"] < 100 else "LBFGS")
        kwargs.setdefault("iter", 10_000)
        try:
            params = aug.optimize_prophet(stan_init, stan_data, **kwargs)
        except RuntimeError:
            if not self.newton_fallback or kwargs["algorithm"] == "Newton":
                raise
            kwargs["algorithm"] = "Newton"
            params = aug.optimize_prophet(stan_init, stan_data, **kwargs)
        return {name: np.reshape(value, (1, -1)) for name, value in params.items()}

    def sampling(self, stan_init, stan_data, samples, **kwargs):
        raise NotImplementedError("augurs does not support MCMC sampling")


m = Prophet()
m.stan_backend = AugursBackend()
m.fit(df)
```

More to come!

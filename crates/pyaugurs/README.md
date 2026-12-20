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

`augurs.ProphetBackend` is a Stan backend for the
[`prophet`](https://pypi.org/project/prophet/) package that finds the same point
estimates as its Stan optimizer, much faster, and with `mcmc_samples`, the same
posterior as its Stan sampler. For a logistic trend with at least 10,000
points it keeps a longer L-BFGS history than Stan and removes the kink in the
changepoints' prior, so it usually ends closer to the optimum; pass
`history_size=5, split_delta=False` to `fit` to match Stan. Assign it to a
model before fitting:

```python
from prophet import Prophet

import augurs as aug

m = Prophet()
m.stan_backend = aug.ProphetBackend()
m.fit(df)
```

Or register it and choose it by name:

```python
aug.register_prophet_backend()
m = Prophet(stan_backend="AUGURS")
```

Either way, `prophet.diagnostics.cross_validation` uses it too.
`aug.optimize_prophet` is the optimizer on its own, taking a Stan backend's
`stan_init` and `stan_data`.

### Prophet

`augurs.Prophet` is a Prophet model that needs neither Stan nor the `prophet`
package. It takes the same options as `prophet.Prophet`, including
`mcmc_samples`, and fits and predicts from the same columns, in a pandas
DataFrame or a dict of arrays. Given a DataFrame, it forecasts in one with
Prophet's columns; given arrays, it returns arrays and never imports pandas:

```python
import numpy as np
import pandas as pd

import augurs as aug

df = pd.DataFrame({
    "ds": pd.date_range("2024-01-01", periods=400, freq="D"),
    "y": np.sin(np.arange(400) * 2 * np.pi / 7) + np.arange(400) / 100,
})
m = aug.Prophet(interval_width=0.9).fit(df)
future = m.make_future_dataframe(periods=30, include_history=False)
forecast = m.predict(future)  # a DataFrame, as `future` is one: ds, trend, yhat_lower, ...

# Holidays work as in Prophet: a table with optional windows and prior scales,
# and a country's holidays from the `holidays` package.
holidays = pd.DataFrame({
    "holiday": "launch",
    "ds": pd.to_datetime(["2024-03-01", "2025-03-01"]),
    "lower_window": -1,
    "upper_window": 2,
})
m = aug.Prophet(holidays=holidays).add_country_holidays("US").fit(df)

# Store a fitted model and load it later. Without its history, the JSON is a
# few KB whatever the length of the training data.
m = aug.Prophet.from_json(m.to_json(include_history=False))
```

More to come!

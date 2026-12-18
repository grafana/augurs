//! Bindings for the Prophet model and its optimizer.

use numpy::{AllowTypeChange, PyArrayLike1, PyArrayLike2, ToPyArray};
use pyo3::{
    exceptions::{PyKeyError, PyRuntimeError, PyTypeError, PyValueError},
    prelude::*,
    types::{PyBool, PyDict},
};

use std::{collections::HashMap, num::NonZeroU32};

use augurs_prophet::{
    optimizer::{Data, InitialParams, OptimizeOpts},
    Algorithm, Error, FeatureMode, FeaturePrediction, GrowthType, NativeOptimizer,
    OptProphetOptions, Optimizer, PositiveFloat, PredictionData, Regressor, Scaling, Seasonality,
    SeasonalityOption, Standardize, TrainingData, TrendIndicator,
};

/// Find the maximum likelihood estimate of the Prophet model's parameters.
///
/// This takes the same arguments as the `fit` method of a Python Prophet
/// Stan backend (`prophet.models.IStanBackend`), so it can replace Stan
/// as the optimizer used by the `prophet` package.
///
/// :param init: the initial parameters: `k`, `m`, `delta`, `beta` and `sigma_obs`.
/// :param data: the data for the Prophet Stan model: `T`, `S`, `K`, `tau`,
///              `trend_indicator`, `y`, `t`, `cap`, `t_change`, `s_a`, `s_m`,
///              `X` and `sigmas`. Arrays can be anything numpy can convert,
///              such as lists, numpy arrays or pandas objects.
/// :param algorithm: one of `"LBFGS"` (the default), `"Newton"` or `"BFGS"`,
///                   ignoring case. BFGS isn't implemented, so L-BFGS is used
///                   instead. The options below other than `iter` and
///                   `jacobian` only apply to L-BFGS.
/// :param iter: the maximum number of iterations. The default is 2000.
/// :param init_alpha: the first step size of the line search. The default is 0.001.
/// :param tol_obj: convergence tolerance on changes in the objective. The default is 1e-12.
/// :param tol_rel_obj: convergence tolerance on relative changes in the objective.
///                     The default is 1e4.
/// :param tol_grad: convergence tolerance on the gradient norm. The default is 1e-8.
/// :param tol_rel_grad: convergence tolerance on the relative gradient norm.
///                      The default is 1e7.
/// :param tol_param: convergence tolerance on changes in the parameters. The default is 1e-8.
/// :param history_size: the number of updates used to approximate the Hessian.
///                      The default is 5.
/// :param jacobian: whether to include the Jacobian adjustment for the
///                  log-transformed `sigma_obs`, which finds the MAP rather
///                  than the MLE. The default is `False`, as in Python Prophet.
/// :return: a dict with the optimized `k`, `m` and `sigma_obs` as floats, and
///          `delta`, `beta` and `trend` as numpy arrays.
/// :raises RuntimeError: if the optimization fails.
#[pyfunction]
#[pyo3(signature = (init, data, **opts))]
pub fn optimize_prophet<'py>(
    py: Python<'py>,
    init: &Bound<'py, PyDict>,
    data: &Bound<'py, PyDict>,
    opts: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let init = InitialParams {
        k: item(init, "k")?.extract()?,
        m: item(init, "m")?.extract()?,
        delta: floats(init, "delta")?,
        beta: floats(init, "beta")?,
        sigma_obs: positive(item(init, "sigma_obs")?.extract()?)?,
    };
    let x: PyArrayLike2<'py, f64, AllowTypeChange> = item(data, "X")?.extract()?;
    let data = Data {
        T: item(data, "T")?.extract()?,
        S: item(data, "S")?.extract()?,
        K: item(data, "K")?.extract()?,
        tau: positive(item(data, "tau")?.extract()?)?,
        trend_indicator: match item(data, "trend_indicator")?.extract::<i32>()? {
            0 => TrendIndicator::Linear,
            1 => TrendIndicator::Logistic,
            2 => TrendIndicator::Flat,
            other => {
                return Err(PyValueError::new_err(format!(
                    "trend_indicator must be 0, 1 or 2, got {other}"
                )))
            }
        },
        y: floats(data, "y")?,
        t: floats(data, "t")?,
        cap: floats(data, "cap")?,
        t_change: floats(data, "t_change")?,
        s_a: ints(data, "s_a")?,
        s_m: ints(data, "s_m")?,
        // Row-major, as the Stan model expects.
        X: x.as_array().iter().copied().collect(),
        sigmas: floats(data, "sigmas")?
            .into_iter()
            .map(positive)
            .collect::<PyResult<_>>()?,
    };
    let opts = optimize_opts("optimize_prophet", opts)?;

    let params = py
        .detach(|| {
            NativeOptimizer::new()
                .optimize(&init, &data, &opts)
                .map_err(|e| e.to_string())
        })
        .map_err(PyRuntimeError::new_err)?;

    let out = PyDict::new(py);
    out.set_item("k", params.k)?;
    out.set_item("m", params.m)?;
    out.set_item("sigma_obs", *params.sigma_obs)?;
    out.set_item("delta", params.delta.to_pyarray(py))?;
    out.set_item("beta", params.beta.to_pyarray(py))?;
    out.set_item("trend", params.trend.to_pyarray(py))?;
    Ok(out)
}

fn item<'py>(dict: &Bound<'py, PyDict>, key: &str) -> PyResult<Bound<'py, PyAny>> {
    dict.get_item(key)?
        .ok_or_else(|| PyKeyError::new_err(key.to_string()))
}

fn floats(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<Vec<f64>> {
    let array: PyArrayLike1<'_, f64, AllowTypeChange> = item(dict, key)?.extract()?;
    Ok(array.as_array().to_vec())
}

fn ints(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<Vec<i32>> {
    let array: PyArrayLike1<'_, i32, AllowTypeChange> = item(dict, key)?.extract()?;
    Ok(array.as_array().to_vec())
}

fn positive(x: f64) -> PyResult<PositiveFloat> {
    x.try_into()
        .map_err(|_| PyValueError::new_err(format!("expected a positive number, got {x}")))
}

fn optimize_opts(func: &str, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<OptimizeOpts> {
    let mut opts = OptimizeOpts::default();
    for (key, value) in kwargs.into_iter().flatten() {
        let key: String = key.extract()?;
        match key.as_str() {
            "algorithm" => {
                let algorithm: String = value.extract()?;
                opts.algorithm = Some(match algorithm.to_lowercase().as_str() {
                    "lbfgs" => Algorithm::Lbfgs,
                    "bfgs" => Algorithm::Bfgs,
                    "newton" => Algorithm::Newton,
                    _ => {
                        return Err(PyValueError::new_err(format!(
                            "unknown algorithm {algorithm:?}, expected one of LBFGS, BFGS or Newton"
                        )))
                    }
                });
            }
            "iter" => opts.iter = Some(value.extract()?),
            "init_alpha" => opts.init_alpha = Some(value.extract()?),
            "tol_obj" => opts.tol_obj = Some(value.extract()?),
            "tol_rel_obj" => opts.tol_rel_obj = Some(value.extract()?),
            "tol_grad" => opts.tol_grad = Some(value.extract()?),
            "tol_rel_grad" => opts.tol_rel_grad = Some(value.extract()?),
            "tol_param" => opts.tol_param = Some(value.extract()?),
            "history_size" => opts.history_size = Some(value.extract()?),
            "jacobian" => opts.jacobian = Some(value.extract()?),
            _ => {
                return Err(PyTypeError::new_err(format!(
                    "{func}() got an unexpected keyword argument '{key}'"
                )))
            }
        }
    }
    Ok(opts)
}

/// A Prophet forecasting model, fitted with augurs' native optimizer instead of Stan.
///
/// The keyword arguments are those of `prophet.Prophet`, apart from
/// `holidays`, `mcmc_samples` and `stan_backend`, which aren't supported.
/// An argument that is left out or `None` takes Prophet's default.
///
/// Like `prophet.Prophet`, the model is fitted to and predicts from a table
/// of columns, such as a pandas DataFrame or a dict of arrays: `ds` holds the
/// timestamps, as numpy `datetime64` values without a timezone or as integer
/// seconds since the Unix epoch; `y` the values; `cap` and `floor` the
/// logistic growth bounds; and there is a column for each regressor and for
/// each condition of a conditional seasonality.
#[derive(Debug)]
#[pyclass(module = "augurs")]
pub struct Prophet {
    inner: augurs_prophet::Prophet<NativeOptimizer>,
    /// Whether `fit` has been called, even if it failed: fitting adds the
    /// automatic seasonalities to the model, so it can only be done once.
    fit_called: bool,
}

#[pymethods]
impl Prophet {
    #[new]
    #[pyo3(signature = (**opts))]
    fn new(opts: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut o = OptProphetOptions::default();
        for (key, value) in opts.into_iter().flatten() {
            let key: String = key.extract()?;
            if value.is_none() {
                continue;
            }
            match key.as_str() {
                "growth" => {
                    o.growth = Some(match value.extract::<String>()?.as_str() {
                        "linear" => GrowthType::Linear,
                        "logistic" => GrowthType::Logistic,
                        "flat" => GrowthType::Flat,
                        other => {
                            return Err(invalid(&key, other, "'linear', 'logistic' or 'flat'"))
                        }
                    })
                }
                "changepoints" => o.changepoints = Some(timestamps(&value)?),
                "n_changepoints" => o.n_changepoints = Some(value.extract()?),
                // As in Python prophet, a range of 0 leaves no room for changepoints.
                "changepoint_range" => match value.extract()? {
                    0.0 => o.n_changepoints = Some(0),
                    range => o.changepoint_range = Some(positive(range)?),
                },
                "yearly_seasonality" => o.yearly_seasonality = Some(seasonality_option(&value)?),
                "weekly_seasonality" => o.weekly_seasonality = Some(seasonality_option(&value)?),
                "daily_seasonality" => o.daily_seasonality = Some(seasonality_option(&value)?),
                "seasonality_mode" => o.seasonality_mode = Some(feature_mode(&key, &value)?),
                "holidays_mode" => o.holidays_mode = Some(feature_mode(&key, &value)?),
                "seasonality_prior_scale" => {
                    o.seasonality_prior_scale = Some(positive(value.extract()?)?)
                }
                "holidays_prior_scale" => {
                    o.holidays_prior_scale = Some(positive(value.extract()?)?)
                }
                "changepoint_prior_scale" => {
                    o.changepoint_prior_scale = Some(positive(value.extract()?)?)
                }
                "interval_width" => {
                    o.interval_width =
                        Some(value.extract::<f64>()?.try_into().map_err(prophet_error)?)
                }
                "uncertainty_samples" => o.uncertainty_samples = Some(value.extract()?),
                "scaling" => {
                    o.scaling = Some(match value.extract::<String>()?.as_str() {
                        "absmax" => Scaling::AbsMax,
                        "minmax" => Scaling::MinMax,
                        other => return Err(invalid(&key, other, "'absmax' or 'minmax'")),
                    })
                }
                _ => {
                    return Err(PyTypeError::new_err(format!(
                        "Prophet() got an unexpected keyword argument '{key}'"
                    )))
                }
            }
        }
        Ok(Self {
            inner: augurs_prophet::Prophet::new(o.into(), NativeOptimizer::new()),
            fit_called: false,
        })
    }

    /// Add a seasonal component with the given period and number of Fourier terms.
    ///
    /// :param name: the name of the seasonality.
    /// :param period: the period of the seasonality, in days.
    /// :param fourier_order: the number of Fourier terms to use.
    /// :param prior_scale: the prior scale; defaults to `seasonality_prior_scale`.
    /// :param mode: `'additive'` or `'multiplicative'`; defaults to `seasonality_mode`.
    /// :param condition_name: the name of a boolean column; the seasonality only
    ///                        applies where it is true.
    /// :return: the model.
    #[pyo3(signature = (name, period, fourier_order, prior_scale=None, mode=None, condition_name=None))]
    fn add_seasonality<'py>(
        mut slf: PyRefMut<'py, Self>,
        name: String,
        period: f64,
        fourier_order: u32,
        prior_scale: Option<f64>,
        mode: Option<&Bound<'py, PyAny>>,
        condition_name: Option<String>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let fourier_order = NonZeroU32::new(fourier_order)
            .ok_or_else(|| PyValueError::new_err("fourier_order must be positive"))?;
        let mut seasonality = Seasonality::new(positive(period)?, fourier_order);
        if let Some(prior_scale) = prior_scale {
            seasonality = seasonality.with_prior_scale(positive(prior_scale)?);
        }
        if let Some(mode) = mode {
            seasonality = seasonality.with_mode(feature_mode("mode", mode)?);
        }
        if let Some(condition_name) = condition_name {
            seasonality = seasonality.with_condition(condition_name);
        }
        slf.inner
            .add_seasonality(name, seasonality)
            .map_err(prophet_error)?;
        Ok(slf)
    }

    /// Add an extra regressor, whose values the training and prediction data
    /// must have in a column of the same name.
    ///
    /// :param name: the name of the regressor.
    /// :param prior_scale: the prior scale; defaults to `holidays_prior_scale`.
    /// :param standardize: `'auto'` (the default) standardizes the regressor
    ///                     unless it is binary; `True` or `False` decides.
    /// :param mode: `'additive'` or `'multiplicative'`; defaults to `seasonality_mode`.
    /// :return: the model.
    #[pyo3(signature = (name, prior_scale=None, standardize=None, mode=None))]
    fn add_regressor<'py>(
        mut slf: PyRefMut<'py, Self>,
        name: String,
        prior_scale: Option<f64>,
        standardize: Option<&Bound<'py, PyAny>>,
        mode: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let mode = match mode {
            Some(mode) => feature_mode("mode", mode)?,
            None => slf.inner.opts().seasonality_mode,
        };
        let standardize = match standardize {
            None => Standardize::Auto,
            Some(s) if s.is_instance_of::<PyBool>() => {
                if s.extract()? {
                    Standardize::Yes
                } else {
                    Standardize::No
                }
            }
            Some(s) => match s.extract::<String>()?.as_str() {
                "auto" => Standardize::Auto,
                other => return Err(invalid("standardize", other, "'auto', True or False")),
            },
        };
        let mut regressor = match mode {
            FeatureMode::Additive => Regressor::additive(),
            FeatureMode::Multiplicative => Regressor::multiplicative(),
        }
        .with_standardize(standardize);
        if let Some(prior_scale) = prior_scale {
            regressor = regressor.with_prior_scale(positive(prior_scale)?);
        }
        slf.inner.add_regressor(name, regressor);
        Ok(slf)
    }

    /// Fit the model to historical data.
    ///
    /// :param df: the training data: `ds` and `y` columns, `cap` for logistic
    ///            growth, optionally `floor`, and a column for each regressor
    ///            and seasonality condition.
    /// :param opts: optimizer options, as for `optimize_prophet`.
    /// :return: the model.
    /// :raises RuntimeError: if the optimization fails.
    #[pyo3(signature = (df, **opts))]
    fn fit<'py>(
        mut slf: PyRefMut<'py, Self>,
        df: &Bound<'py, PyAny>,
        opts: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        if slf.fit_called || slf.inner.is_fitted() {
            return Err(PyRuntimeError::new_err(
                "a Prophet model can only be fit once; create a new one",
            ));
        }
        let opts = optimize_opts("fit", opts)?;
        let mut data = TrainingData::new(timestamps(&df.get_item("ds")?)?, column(df, "y")?)
            .map_err(prophet_error)?;
        if let Some(cap) = optional_column(df, "cap")? {
            data = data.with_cap(cap).map_err(prophet_error)?;
        }
        if let Some(floor) = optional_column(df, "floor")? {
            data = data.with_floor(floor).map_err(prophet_error)?;
        }
        let (regressors, conditions) = slf.extra_columns(df)?;
        data = data
            .with_regressors(regressors)
            .and_then(|d| d.with_seasonality_conditions(conditions))
            .map_err(prophet_error)?;
        slf.fit_called = true;
        let py = slf.py();
        let inner = &mut slf.inner;
        py.detach(|| inner.fit(data, opts)).map_err(prophet_error)?;
        Ok(slf)
    }

    /// Predict using the fitted model.
    ///
    /// :param df: the dates to predict for, in a `ds` column, with `cap`,
    ///            `floor`, regressor and condition columns as in training.
    ///            Defaults to the training data.
    /// :return: a dict of numpy arrays: `ds` as `datetime64[s]`, `yhat` and
    ///          `trend`, and `yhat_lower`, `yhat_upper`, `trend_lower` and
    ///          `trend_upper` unless `uncertainty_samples` is 0.
    /// :raises RuntimeError: if the model hasn't been fitted, or `df` is
    ///                       left out and the model was loaded without its history.
    #[pyo3(signature = (df=None))]
    fn predict<'py>(
        &self,
        py: Python<'py>,
        df: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let data = match df {
            None => None,
            Some(df) => {
                let mut data = PredictionData::new(timestamps(&df.get_item("ds")?)?);
                if let Some(cap) = optional_column(df, "cap")? {
                    data = data.with_cap(cap).map_err(prophet_error)?;
                }
                if let Some(floor) = optional_column(df, "floor")? {
                    data = data.with_floor(floor).map_err(prophet_error)?;
                }
                let (regressors, conditions) = self.extra_columns(df)?;
                Some(
                    data.with_regressors(regressors)
                        .and_then(|d| d.with_seasonality_conditions(conditions))
                        .map_err(prophet_error)?,
                )
            }
        };
        let predictions = py
            .detach(|| self.inner.predict(data))
            .map_err(prophet_error)?;

        let out = PyDict::new(py);
        let ds = predictions.ds.to_pyarray(py);
        out.set_item("ds", ds.call_method1("astype", ("datetime64[s]",))?)?;
        let set = |name: &str, p: FeaturePrediction| -> PyResult<()> {
            out.set_item(name, p.point.to_pyarray(py))?;
            if let (Some(lower), Some(upper)) = (p.lower, p.upper) {
                out.set_item(format!("{name}_lower"), lower.to_pyarray(py))?;
                out.set_item(format!("{name}_upper"), upper.to_pyarray(py))?;
            }
            Ok(())
        };
        set("yhat", predictions.yhat)?;
        set("trend", predictions.trend)?;
        Ok(out)
    }

    /// Serialize the model, fitted or not, to a JSON string.
    ///
    /// :param include_history: whether to include the training data, which
    ///                         `predict` uses when called without data. Leaving
    ///                         it out makes the JSON much smaller, and its size
    ///                         independent of the length of the training data.
    /// :return: the JSON string; `Prophet.from_json` reads it back.
    #[pyo3(signature = (include_history=true))]
    fn to_json(&self, include_history: bool) -> PyResult<String> {
        let mut value =
            serde_json::to_value(&self.inner).map_err(|e| PyValueError::new_err(e.to_string()))?;
        if !include_history {
            if let Some(fields) = value.as_object_mut() {
                fields.remove("history");
                fields.remove("history_dates");
            }
            // The fitted trend at each training point; predicting doesn't use it.
            if let Some(trend) = value.pointer_mut("/optimized/trend") {
                *trend = serde_json::Value::Array(vec![]);
            }
        }
        Ok(value.to_string())
    }

    /// Load a model serialized with `to_json`.
    ///
    /// :param json: the JSON string.
    /// :return: the model.
    #[staticmethod]
    fn from_json(json: &str) -> PyResult<Self> {
        serde_json::from_str(json)
            .map(|inner| Self {
                inner,
                fit_called: false,
            })
            .map_err(|e| PyValueError::new_err(format!("invalid Prophet model JSON: {e}")))
    }
}

/// A model's regressor and condition columns.
type ExtraColumns = (HashMap<String, Vec<f64>>, HashMap<String, Vec<bool>>);

impl Prophet {
    /// The regressor and condition columns the model needs from `df`.
    fn extra_columns(&self, df: &Bound<'_, PyAny>) -> PyResult<ExtraColumns> {
        let regressors = self
            .inner
            .regressor_names()
            .map(|name| Ok((name.to_string(), column(df, name)?)))
            .collect::<PyResult<_>>()?;
        let conditions = self
            .inner
            .condition_names()
            .map(|name| {
                let col: PyArrayLike1<'_, bool, AllowTypeChange> = df.get_item(name)?.extract()?;
                Ok((name.to_string(), col.as_array().to_vec()))
            })
            .collect::<PyResult<_>>()?;
        Ok((regressors, conditions))
    }
}

fn column(df: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<f64>> {
    let col: PyArrayLike1<'_, f64, AllowTypeChange> = df.get_item(name)?.extract()?;
    Ok(col.as_array().to_vec())
}

fn optional_column(df: &Bound<'_, PyAny>, name: &str) -> PyResult<Option<Vec<f64>>> {
    if df.contains(name)? {
        column(df, name).map(Some)
    } else {
        Ok(None)
    }
}

/// Timestamps in seconds, from `datetime64` values or integer seconds.
fn timestamps(values: &Bound<'_, PyAny>) -> PyResult<Vec<i64>> {
    let mut array = values
        .py()
        .import("numpy")?
        .call_method1("asarray", (values,))?;
    match array.getattr("dtype")?.getattr("kind")?.extract::<String>()?.as_str() {
        "M" => {
            let numpy = values.py().import("numpy")?;
            if numpy.call_method1("isnat", (&array,))?.call_method0("any")?.extract()? {
                return Err(PyValueError::new_err("found a missing (NaT) timestamp"));
            }
            array = array
                .call_method1("astype", ("datetime64[s]",))?
                .call_method1("astype", ("int64",))?
        }
        "i" | "u" => {}
        _ => {
            return Err(PyValueError::new_err(
                "timestamps must be numpy datetime64 values without a timezone, or integer seconds since the Unix epoch",
            ))
        }
    }
    let array: PyArrayLike1<'_, i64, AllowTypeChange> = array.extract()?;
    Ok(array.as_array().to_vec())
}

fn seasonality_option(value: &Bound<'_, PyAny>) -> PyResult<SeasonalityOption> {
    if value.is_instance_of::<PyBool>() {
        return Ok(SeasonalityOption::Manual(value.extract()?));
    }
    if let Ok(s) = value.extract::<String>() {
        return match s.as_str() {
            "auto" => Ok(SeasonalityOption::Auto),
            other => Err(invalid(
                "seasonality",
                other,
                "'auto', a bool or a number of Fourier terms",
            )),
        };
    }
    // As in Prophet, 0 Fourier terms turns the seasonality off.
    let order: u32 = value.extract()?;
    Ok(NonZeroU32::new(order).map_or(SeasonalityOption::Manual(false), SeasonalityOption::Fourier))
}

fn feature_mode(key: &str, value: &Bound<'_, PyAny>) -> PyResult<FeatureMode> {
    match value.extract::<String>()?.as_str() {
        "additive" => Ok(FeatureMode::Additive),
        "multiplicative" => Ok(FeatureMode::Multiplicative),
        other => Err(invalid(key, other, "'additive' or 'multiplicative'")),
    }
}

fn invalid(key: &str, got: &str, expected: &str) -> PyErr {
    PyValueError::new_err(format!("invalid {key} {got:?}, expected {expected}"))
}

fn prophet_error(e: Error) -> PyErr {
    match e {
        Error::OptimizationFailed(_) | Error::ModelNotFit | Error::MissingHistory => {
            PyRuntimeError::new_err(e.to_string())
        }
        _ => PyValueError::new_err(e.to_string()),
    }
}

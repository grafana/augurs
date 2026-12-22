//! Bindings for the Prophet model and its optimizer.

use numpy::{
    ndarray::{Array1, Array2, Axis},
    AllowTypeChange, PyArrayLike1, PyArrayLike2, ToPyArray,
};
use pyo3::{
    exceptions::{
        PyImportError, PyKeyError, PyNotImplementedError, PyRuntimeError, PyTypeError, PyValueError,
    },
    prelude::*,
    sync::PyOnceLock,
    types::{PyBool, PyDict, PyFloat, PyInt, PyString, PyTuple, PyType},
};
use serde::{Deserialize, Serialize};

use std::{
    collections::{HashMap, HashSet},
    ffi::CStr,
    num::NonZeroU32,
};

use augurs_prophet::{
    optimizer::{Data, InitialParams, OptimizeOpts, OptimizedParams, SampleOpts, Samples},
    Algorithm, Error, FeatureMode, GrowthType, Holiday, HolidayOccurrence, NativeOptimizer,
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
///                      The default is Stan's, 5, except for a logistic trend
///                      with at least 10,000 points, where it is 40: 5 is too
///                      few there for L-BFGS to converge in a reasonable
///                      number of iterations.
/// :param split_delta: whether L-BFGS optimizes the changepoints' rate
///                     adjustments `delta` as `u**2 - v**2`, which removes
///                     the kink in their prior at 0 without changing the
///                     optimum. The default is `True` for a logistic trend
///                     with at least 10,000 points, where splitting speeds
///                     L-BFGS up and keeps it from occasionally stopping far
///                     short of the optimum, and `False` otherwise.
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
    let (init, data) = stan_inputs(init, data)?;
    let opts = optimize_opts("optimize_prophet", opts)?;
    let params = optimize(py, &init, &data, &opts)?;

    let out = PyDict::new(py);
    out.set_item("k", params.k)?;
    out.set_item("m", params.m)?;
    out.set_item("sigma_obs", *params.sigma_obs)?;
    out.set_item("delta", params.delta.to_pyarray(py))?;
    out.set_item("beta", params.beta.to_pyarray(py))?;
    out.set_item("trend", params.trend.to_pyarray(py))?;
    Ok(out)
}

/// Convert a Prophet Stan backend's `stan_init` and `stan_data` dicts.
fn stan_inputs<'py>(
    init: &Bound<'py, PyDict>,
    data: &Bound<'py, PyDict>,
) -> PyResult<(InitialParams, Data)> {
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
    Ok((init, data))
}

/// Run the native optimizer without holding the GIL.
fn optimize(
    py: Python<'_>,
    init: &InitialParams,
    data: &Data,
    opts: &OptimizeOpts,
) -> PyResult<OptimizedParams> {
    py.detach(|| {
        NativeOptimizer::new()
            .optimize(init, data, opts)
            .map_err(|e| e.to_string())
    })
    .map_err(PyRuntimeError::new_err)
}

/// The native optimizer, with the defaults of Prophet's CmdStanPy backend:
/// Newton for fewer than 100 points and otherwise L-BFGS, `iter=10000`,
/// and, with `newton_fallback`, Newton again if L-BFGS fails.
#[derive(Debug, Clone, Copy)]
struct ProphetDefaults {
    newton_fallback: bool,
}

impl Default for ProphetDefaults {
    fn default() -> Self {
        Self {
            newton_fallback: true,
        }
    }
}

impl Optimizer for ProphetDefaults {
    fn optimize(
        &self,
        init: &InitialParams,
        data: &Data,
        opts: &OptimizeOpts,
    ) -> Result<OptimizedParams, augurs_prophet::optimizer::Error> {
        let mut opts = opts.clone();
        opts.algorithm.get_or_insert(if data.T < 100 {
            Algorithm::Newton
        } else {
            Algorithm::Lbfgs
        });
        opts.iter.get_or_insert(10_000);
        match NativeOptimizer::new().optimize(init, data, &opts) {
            Err(e) if self.newton_fallback && opts.algorithm != Some(Algorithm::Newton) => {
                Python::attach(|py| {
                    py.import("logging")?
                        .call_method1("getLogger", ("prophet.models",))?
                        .call_method1(
                            "warning",
                            (format!(
                                "Optimization terminated abnormally ({e}). Falling back to Newton."
                            ),),
                        )
                        .map(drop)
                })
                .map_err(augurs_prophet::optimizer::Error::custom)?;
                opts.algorithm = Some(Algorithm::Newton);
                NativeOptimizer::new().optimize(init, data, &opts)
            }
            result => result,
        }
    }

    fn sample(
        &self,
        init: &InitialParams,
        data: &Data,
        opts: &SampleOpts,
    ) -> Result<Samples, augurs_prophet::optimizer::Error> {
        NativeOptimizer::new().sample(init, data, opts)
    }
}

/// Sample the model's parameters with MCMC.
fn sample(
    py: Python<'_>,
    init: &InitialParams,
    data: &Data,
    opts: &SampleOpts,
) -> PyResult<Samples> {
    let samples = py
        .detach(|| {
            NativeOptimizer::new()
                .sample(init, data, opts)
                .map_err(|e| e.to_string())
        })
        .map_err(PyRuntimeError::new_err)?;
    warn_of_problems(py, &samples)?;
    Ok(samples)
}

/// Warn, as CmdStanPy does, of divergences and of draws that hit the
/// maximum tree depth, and of chains moved to the best.
fn warn_of_problems(py: Python<'_>, samples: &Samples) -> PyResult<()> {
    let n = samples.len();
    let mut warnings = Vec::new();
    if samples.divergences > 0 {
        warnings.push(format!(
            "{} of {n} draws ended in a divergence. Increasing adapt_delta may help.",
            samples.divergences
        ));
    }
    if samples.max_treedepth_hits > 0 {
        warnings.push(format!(
            "{} of {n} draws hit the maximum tree depth. Increasing max_treedepth may help.",
            samples.max_treedepth_hits
        ));
    }
    if samples.rescued_chains > 0 {
        let chains = match samples.rescued_chains {
            1 => "1 chain was".to_string(),
            n => format!("{n} chains were"),
        };
        warnings.push(format!(
            "{chains} far behind the best early in warmup, so moved to its position. \
             Pass rescue_chains=False to keep the chains independent."
        ));
    }
    if !warnings.is_empty() {
        let logger = py
            .import("logging")?
            .call_method1("getLogger", ("augurs",))?;
        for warning in warnings {
            logger.call_method1("warning", (warning,))?;
        }
    }
    Ok(())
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
        // As for `sample_opts`, `None` means the default.
        if value.is_none() {
            continue;
        }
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
            "split_delta" => opts.split_delta = Some(value.extract()?),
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

/// Keyword arguments, in order.
type Kwargs<'py> = Vec<(String, Bound<'py, PyAny>)>;

/// Read the sampling options of CmdStanPy's `sample` that augurs supports,
/// and augurs's own, dropping those that only affect how CmdStanPy runs,
/// and returning the others. `samples` is Prophet's `mcmc_samples`: as in Prophet, half are
/// warmup and half are draws, in each of 4 chains.
fn sample_opts<'py>(
    samples: u32,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<(SampleOpts, Kwargs<'py>)> {
    let mut opts = SampleOpts::default()
        .with_chains(4)
        .with_warmup(samples / 2)
        .with_samples(samples / 2);
    let mut rest = Vec::new();
    for (key, value) in kwargs.into_iter().flatten() {
        let key: String = key.extract()?;
        if value.is_none() {
            continue;
        }
        match key.as_str() {
            "chains" => opts.chains = Some(value.extract()?),
            "iter_warmup" => opts.warmup = Some(value.extract()?),
            "seed" => opts.seed = Some(value.extract()?),
            "adapt_delta" => opts.adapt_delta = Some(value.extract()?),
            "max_treedepth" => opts.max_treedepth = Some(value.extract()?),
            "disperse_starts" => opts.disperse_starts = Some(value.extract()?),
            "rescue_chains" => opts.rescue_chains = Some(value.extract()?),
            // Prophet sets `iter_sampling` from `samples`, replacing any given.
            "iter_sampling" => {}
            k if CMDSTANPY_ONLY_OPTIONS.contains(&k)
                || CMDSTANPY_ONLY_SAMPLE_OPTIONS.contains(&k) => {}
            _ => rest.push((key, value)),
        }
    }
    Ok((opts, rest))
}

/// The name the `prophet` package knows `ProphetBackend` by.
const BACKEND_NAME: &str = "AUGURS";

/// Options of CmdStanPy's `optimize` that don't change the estimate, which
/// `ProphetBackend.fit` accepts and ignores.
const CMDSTANPY_ONLY_OPTIONS: [&str; 9] = [
    "seed",
    "output_dir",
    "sig_figs",
    "save_profile",
    "save_iterations",
    "show_console",
    "refresh",
    "time_fmt",
    "timeout",
];

/// CmdStanPy's `sample` options that only affect how it runs or what it
/// writes, which sampling ignores along with `CMDSTANPY_ONLY_OPTIONS`.
const CMDSTANPY_ONLY_SAMPLE_OPTIONS: [&str; 5] = [
    "parallel_chains",
    "threads_per_chain",
    "show_progress",
    "force_one_process_per_chain",
    "save_latent_dynamics",
];

/// A Stan backend for the `prophet` package that fits models with augurs'
/// native optimizer instead of Stan.
///
/// Assign it to a model before fitting:
///
/// ```python
/// from prophet import Prophet
/// import augurs as aug
///
/// m = Prophet()
/// m.stan_backend = aug.ProphetBackend()
/// m.fit(df)
/// ```
///
/// It fits like Prophet's CmdStanPy backend: Newton for fewer than 100
/// points, otherwise L-BFGS, with `iter=10000`, falling back to Newton if
/// L-BFGS fails and `newton_fallback` is set. The exception is a logistic
/// trend with at least 10,000 points, where L-BFGS keeps a longer history
/// than Stan's and splits the changepoints' rate adjustments, unless
/// `history_size` and `split_delta` say otherwise. Keyword arguments to
/// `Prophet.fit` are those of `optimize_prophet`, plus `init` (custom
/// initial values, used where they're valid) and `inits` (initial values
/// used as given). CmdStanPy's options that don't change the estimate,
/// such as `seed` and `show_console`, are ignored.
///
/// Creating one calls `register_prophet_backend`, so that `cross_validation`
/// and regressor models, which recreate the model by backend name, use it too.
/// With `mcmc_samples`, it samples with augurs' port of Stan's No-U-Turn
/// sampler: see `sampling`.
///
/// :param newton_fallback: whether to retry with Newton if L-BFGS fails.
#[derive(Debug)]
#[pyclass(module = "augurs")]
pub struct ProphetBackend {
    /// Whether to retry with Newton if L-BFGS fails.
    #[pyo3(get, set)]
    newton_fallback: bool,
}

#[pymethods]
impl ProphetBackend {
    #[new]
    #[pyo3(signature = (newton_fallback = true))]
    fn new(py: Python<'_>, newton_fallback: bool) -> PyResult<Self> {
        match register_prophet_backend(py) {
            // Without `prophet` there's nothing to register with.
            Err(e) if e.is_instance_of::<PyImportError>(py) => {}
            result => result?,
        }
        Ok(Self { newton_fallback })
    }

    /// The name the `prophet` package knows this backend by: `"AUGURS"`.
    #[staticmethod]
    fn get_type() -> &'static str {
        BACKEND_NAME
    }

    /// There's no compiled model to load, so this returns `None`.
    fn load_model(&self) {}

    /// Always `None`, as there's no Stan fit. Prophet copies it after fitting.
    #[getter]
    fn stan_fit(&self) {}

    /// Set options, as for Prophet's Stan backends. The only option is
    /// `newton_fallback`.
    ///
    /// :raises ValueError: for any other option.
    #[pyo3(signature = (**options))]
    fn set_options(&mut self, options: Option<&Bound<'_, PyDict>>) -> PyResult<()> {
        for (key, value) in options.into_iter().flatten() {
            let key: String = key.extract()?;
            match key.as_str() {
                "newton_fallback" => self.newton_fallback = value.is_truthy()?,
                _ => return Err(PyValueError::new_err(format!("Unknown option {key}"))),
            }
        }
        Ok(())
    }

    /// Does nothing: unlike Stan, augurs leaves no output files behind.
    fn cleanup(&self) {}

    /// Fit the Prophet model's parameters, as Prophet's Stan backends do.
    ///
    /// :return: `k`, `m`, `sigma_obs`, `delta`, `beta` and `trend` as
    ///          arrays with one row, like the CmdStanPy backend's.
    /// :raises RuntimeError: if the optimization fails, after falling back
    ///                       to Newton if `newton_fallback` is set.
    #[pyo3(signature = (stan_init, stan_data, **kwargs))]
    fn fit<'py>(
        &self,
        py: Python<'py>,
        stan_init: &Bound<'py, PyDict>,
        stan_data: &Bound<'py, PyDict>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let kwargs = match kwargs {
            Some(kwargs) => kwargs.copy()?,
            None => PyDict::new(py),
        };
        for option in CMDSTANPY_ONLY_OPTIONS {
            if kwargs.contains(option)? {
                kwargs.del_item(option)?;
            }
        }
        let init = if let Some(inits) = kwargs.get_item("inits")? {
            kwargs.del_item("inits")?;
            inits.cast_into::<PyDict>()?
        } else if let Some(custom) = kwargs.get_item("init")? {
            kwargs.del_item("init")?;
            sanitize_custom_inits(py, stan_init, &custom)?
        } else {
            stan_init.clone()
        };
        let (init, data) = stan_inputs(&init, stan_data)?;
        let opts = optimize_opts("fit", Some(&kwargs))?;
        let optimizer = ProphetDefaults {
            newton_fallback: self.newton_fallback,
        };
        let params = py
            .detach(|| {
                optimizer
                    .optimize(&init, &data, &opts)
                    .map_err(|e| e.to_string())
            })
            .map_err(PyRuntimeError::new_err)?;

        let row = |values: Vec<f64>| Array1::from(values).insert_axis(Axis(0)).to_pyarray(py);
        let out = PyDict::new(py);
        out.set_item("k", row(vec![params.k]))?;
        out.set_item("m", row(vec![params.m]))?;
        out.set_item("sigma_obs", row(vec![*params.sigma_obs]))?;
        out.set_item("delta", row(params.delta))?;
        out.set_item("beta", row(params.beta))?;
        out.set_item("trend", row(params.trend))?;
        Ok(out)
    }

    /// Sample the Prophet model's parameters with MCMC, as Prophet's Stan
    /// backends do when `mcmc_samples` is set. Like the CmdStanPy backend,
    /// this runs 4 chains of `samples // 2` warmup and `samples // 2`
    /// sampling iterations, starting from `inits` or `init` if given and
    /// otherwise from `stan_init`.
    ///
    /// Except that for a logistic trend with only additive features, whose
    /// chains can settle in modes much poorer than the best, it starts them
    /// from different points without `inits` or `init`, unless
    /// `disperse_starts=False`: the first where the trend fits best, and the
    /// others from random `k` and `m`. And unless `rescue_chains=False`, it
    /// moves any chain far behind the best early in warmup to the best's
    /// position, with a warning on the `augurs` logger.
    ///
    /// It takes CmdStanPy's `chains`, `iter_warmup`, `seed`, `adapt_delta`,
    /// `max_treedepth`, `inits` and `init` options, and `disperse_starts`
    /// and `rescue_chains`. Options that only affect how CmdStanPy runs or
    /// what it writes, such as `show_progress` and `parallel_chains`, are
    /// ignored; chains always run in parallel.
    ///
    /// :return: `k`, `m` and `sigma_obs` with a value per draw, and `delta`
    ///          and `beta` with a row per draw, like the CmdStanPy backend's.
    /// :raises TypeError: for other options, such as `thin`.
    /// :raises RuntimeError: if sampling fails.
    #[pyo3(signature = (stan_init, stan_data, samples, **kwargs))]
    fn sampling<'py>(
        &self,
        py: Python<'py>,
        stan_init: &Bound<'py, PyDict>,
        stan_data: &Bound<'py, PyDict>,
        samples: u32,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let (mut opts, rest) = sample_opts(samples, kwargs)?;
        let (mut inits, mut custom) = (None, None);
        for (key, value) in rest {
            match key.as_str() {
                "inits" => inits = Some(value.cast_into::<PyDict>()?),
                "init" => custom = Some(value),
                _ => {
                    return Err(PyTypeError::new_err(format!(
                        "sampling() got an unsupported keyword argument '{key}'"
                    )))
                }
            }
        }
        // Initial values given start every chain.
        if inits.is_some() || custom.is_some() {
            opts.disperse_starts.get_or_insert(false);
        }
        let init = match (inits, custom) {
            (Some(inits), _) => inits,
            (None, Some(custom)) => sanitize_custom_inits(py, stan_init, &custom)?,
            (None, None) => stan_init.clone(),
        };
        let (init, data) = stan_inputs(&init, stan_data)?;
        let samples = sample(py, &init, &data, &opts)?;

        let rows = |rows: &[Vec<f64>], width: usize| -> PyResult<_> {
            let flat = rows.iter().flatten().copied().collect();
            let array = Array2::from_shape_vec((rows.len(), width), flat)
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
            Ok(array.to_pyarray(py))
        };
        let out = PyDict::new(py);
        out.set_item("k", samples.k.to_pyarray(py))?;
        out.set_item("m", samples.m.to_pyarray(py))?;
        let sigma_obs: Vec<f64> = samples.sigma_obs.iter().map(|&s| *s).collect();
        out.set_item("sigma_obs", sigma_obs.to_pyarray(py))?;
        out.set_item("delta", rows(&samples.delta, data.S as usize)?)?;
        out.set_item("beta", rows(&samples.beta, data.K as usize)?)?;
        Ok(out)
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> (Bound<'py, PyType>, (bool,)) {
        (slf.get_type(), (slf.borrow().newton_fallback,))
    }
}

/// Like Prophet 1.6's `sanitize_custom_inits`: use each parameter in
/// `custom` if it's valid, and the one in `default` otherwise.
fn sanitize_custom_inits<'py>(
    py: Python<'py>,
    default: &Bound<'py, PyDict>,
    custom: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let out = default.copy()?;
    let float = py.get_type::<PyFloat>();
    for param in ["k", "m", "sigma_obs"] {
        if let Ok(value) = custom.get_item(param).and_then(|v| float.call1((v,))) {
            out.set_item(param, value)?;
        }
    }
    let numpy = py.import("numpy")?;
    for param in ["delta", "beta"] {
        // Prophet 1.6 also takes lists, e.g. parameters loaded from JSON.
        let value = custom
            .get_item(param)
            .and_then(|v| numpy.call_method1("asarray", (v, "float")));
        if let Ok(value) = value {
            let default_shape = numpy.call_method1("shape", (item(default, param)?,))?;
            if value.getattr("shape")?.eq(default_shape)? {
                out.set_item(param, value)?;
            }
        }
    }
    Ok(out)
}

/// Python code for `make_future_dataframe` and `history_dates`, which follows
/// Prophet's, with pandas only where it's needed.
const FUTURE_DATES: &CStr = cr#"
import re

import numpy as np

# pandas frequencies that are a whole number of a numpy unit, which numpy
# can step through without pandas.
FIXED = re.compile(r"([1-9]\d*)?(D|h|min|s)")
UNITS = {"D": "D", "h": "h", "min": "m", "s": "s"}


def pandas(dataframe):
    """pandas, if the model was fitted to a DataFrame and it can be imported."""
    if dataframe:
        try:
            import pandas

            return pandas
        except ImportError:
            pass
    return None


def history_dates(dates, dataframe):
    pd = pandas(dataframe)
    return dates if pd is None else pd.Series(dates, name="ds")


def make_future_dataframe(dates, dataframe, periods, freq="D", include_history=True):
    if not isinstance(periods, (int, np.integer)) or periods < 0:
        raise ValueError("periods must be a non-negative integer.")
    pd = pandas(dataframe)
    last = dates[-1]
    fixed = FIXED.fullmatch(freq) if pd is None and isinstance(freq, str) else None
    if fixed:
        step = np.timedelta64(int(fixed[1] or 1), UNITS[fixed[2]])
        future = last + step * np.arange(1, periods + 1)
    else:
        try:
            import pandas as date_pd
        except ImportError:
            raise ImportError(
                f"make_future_dataframe needs pandas for freq={freq!r}; install it, "
                "or use a fixed frequency such as 'D', 'h', '15min' or 's'"
            ) from None
        if freq is None:
            # As in Prophet, the tail makes inferring the frequency more reliable.
            freq = date_pd.infer_freq(date_pd.Series(dates).tail(5))
            if freq is None:
                raise Exception("Unable to infer `freq`")
        future = date_pd.date_range(start=last, periods=periods + 1, freq=freq)
        future = future[future > last][:periods].to_numpy()
    if len(future) and (future != future.astype("datetime64[s]")).any():
        raise ValueError(
            f"freq={freq!r} gives dates with a fraction of a second: "
            "augurs' Prophet works in whole seconds"
        )
    ds = np.concatenate((dates, future)) if include_history else future
    if pd is None:
        return {"ds": ds.astype("datetime64[s]")}
    return pd.DataFrame({"ds": ds})
"#;

/// The module of `FUTURE_DATES`, loaded once.
fn future_dates(py: Python<'_>) -> PyResult<&Bound<'_, PyModule>> {
    static MODULE: PyOnceLock<Py<PyModule>> = PyOnceLock::new();
    MODULE
        .get_or_try_init(py, || {
            PyModule::from_code(
                py,
                FUTURE_DATES,
                c"augurs/future_dates.py",
                c"augurs._future_dates",
            )
            .map(Bound::unbind)
        })
        .map(|module| module.bind(py))
}

/// Prophet's default `freq` for `make_future_dataframe`, which can't be
/// `None`: that infers the frequency.
fn daily() -> Py<PyAny> {
    Python::attach(|py| PyString::new(py, "D").into_any().unbind())
}

/// Python code that teaches the `prophet` package the name of a backend.
const REGISTER_BACKEND: &CStr = cr#"
from prophet.models import StanBackendEnum


def register(backend):
    original = StanBackendEnum.get_backend_class
    # Leave a prophet that has its own augurs backend, or is already wrapped, alone.
    if backend.get_type() in StanBackendEnum.__members__ or getattr(
        original, "__augurs__", False
    ):
        return

    def get_backend_class(name):
        if name == backend.get_type():
            return backend
        return original(name)

    get_backend_class.__augurs__ = True
    get_backend_class.__doc__ = original.__doc__
    StanBackendEnum.get_backend_class = staticmethod(get_backend_class)
"#;

/// Let the `prophet` package find `ProphetBackend` by its name, `"AUGURS"`.
///
/// Afterwards `Prophet(stan_backend="AUGURS")` works, and so do
/// `cross_validation` and regressor models, which recreate the model by
/// backend name. This wraps `prophet.models.StanBackendEnum.get_backend_class`;
/// calling it again does nothing, and so does calling it with a version of
/// prophet that has its own `"AUGURS"` backend. Creating a `ProphetBackend`
/// calls it.
///
/// :raises ImportError: if `prophet` isn't installed.
#[pyfunction]
pub fn register_prophet_backend(py: Python<'_>) -> PyResult<()> {
    PyModule::from_code(
        py,
        REGISTER_BACKEND,
        c"augurs/register_prophet_backend.py",
        c"augurs._register_prophet_backend",
    )?
    .getattr("register")?
    .call1((py.get_type::<ProphetBackend>(),))?;
    Ok(())
}

/// A Prophet forecasting model, fitted with augurs' native optimizer instead of Stan.
///
/// The keyword arguments are those of `prophet.Prophet`, apart from
/// `stan_backend`, which isn't supported. With `mcmc_samples`, `fit` samples
/// with augurs' port of Stan's No-U-Turn sampler, as Prophet does with Stan.
/// An argument that is left out or `None` takes Prophet's default.
/// `holidays` is a table like Prophet's: `holiday` and `ds` columns, and
/// optionally `lower_window` and `upper_window` (both or neither) and
/// `prior_scale`.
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
    inner: augurs_prophet::Prophet<ProphetDefaults>,
    /// Whether `fit` has been called, even if it failed: fitting adds the
    /// automatic seasonalities to the model, so it can only be done once.
    fit_called: bool,
    /// The country given to `add_country_holidays`, whose holidays are
    /// combined with `holiday_rows` for the years being fitted or predicted.
    country_holidays: Option<String>,
    /// The `holidays` rows given to the constructor.
    holiday_rows: Vec<HolidayRow>,
    /// Prophet's `mcmc_samples`: if positive, `fit` samples with MCMC.
    mcmc_samples: u32,
    /// Whether `fit` was given a pandas DataFrame, so that `predict` without
    /// data returns one too.
    dataframe: bool,
}

/// What a component's name is for, when checking it with `validate_name`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Component {
    Holiday,
    Seasonality,
    Regressor,
}

/// A row of a Prophet `holidays` table.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct HolidayRow {
    holiday: String,
    ds: i64,
    lower_window: i32,
    upper_window: i32,
    prior_scale: Option<f64>,
}

#[pymethods]
impl Prophet {
    #[new]
    #[pyo3(signature = (**opts))]
    fn new(opts: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut o = OptProphetOptions::default();
        let mut holiday_rows = Vec::new();
        let mut mcmc_samples = 0;
        for (key, value) in opts.into_iter().flatten() {
            let key: String = key.extract()?;
            if value.is_none() {
                continue;
            }
            match key.as_str() {
                "growth" => {
                    o.growth = Some(match value.extract::<String>().ok().as_deref() {
                        Some("linear") => GrowthType::Linear,
                        Some("logistic") => GrowthType::Logistic,
                        Some("flat") => GrowthType::Flat,
                        _ => {
                            return Err(PyValueError::new_err(
                                r#"Parameter "growth" should be "linear", "logistic" or "flat"."#,
                            ))
                        }
                    })
                }
                "changepoints" => o.changepoints = Some(timestamps(&value)?),
                "n_changepoints" => o.n_changepoints = Some(value.extract()?),
                // As in Python prophet, a range of 0 leaves no room for changepoints.
                "changepoint_range" => match value.cast::<PyTuple>() {
                    Ok(window) => o.changepoint_window = Some(changepoint_window(window)?),
                    Err(_) => match value.extract().map_err(|_| {
                        PyValueError::new_err(
                            "changepoint_range must be a number in [0, 1] or a (start, end) tuple of dates",
                        )
                    })? {
                        0.0 => o.n_changepoints = Some(0),
                        range => o.changepoint_range = Some(positive(range)?),
                    },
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
                "mcmc_samples" => mcmc_samples = value.extract()?,
                "holidays" => holiday_rows = holiday_rows_from(&value)?,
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
        for row in &holiday_rows {
            validate_reserved(&row.holiday)?;
        }
        let mut opts: augurs_prophet::ProphetOptions = o.into();
        opts.holidays = holidays(&holiday_rows, *opts.holidays_prior_scale)?;
        Ok(Self {
            inner: augurs_prophet::Prophet::new(opts, ProphetDefaults::default()),
            fit_called: false,
            dataframe: false,
            country_holidays: None,
            holiday_rows,
            mcmc_samples,
        })
    }

    /// Add the holidays of a country, from the `holidays` package, which
    /// must be installed. Like Prophet, the model uses the country's
    /// holidays in the years of the data it fits or predicts.
    ///
    /// :param country_name: the country's code, such as `'US'`.
    /// :return: the model.
    /// :raises AttributeError: if the `holidays` package doesn't know the country.
    /// :raises RuntimeError: if the model has been fitted.
    fn add_country_holidays<'py>(
        mut slf: PyRefMut<'py, Self>,
        country_name: String,
    ) -> PyResult<PyRefMut<'py, Self>> {
        if slf.fit_called || slf.inner.is_fitted() {
            return Err(PyRuntimeError::new_err(
                "Country holidays must be added prior to model fitting.",
            ));
        }
        // As in Prophet, which also checks that the country exists.
        for name in country_holiday_names(slf.py(), &country_name)? {
            slf.validate_name(&name, Component::Holiday)?;
        }
        slf.country_holidays = Some(country_name);
        Ok(slf)
    }

    /// The country given to `add_country_holidays`, if any.
    #[getter]
    fn country_holidays(&self) -> Option<&str> {
        self.country_holidays.as_deref()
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
        fourier_order: i64,
        prior_scale: Option<f64>,
        mode: Option<&Bound<'py, PyAny>>,
        condition_name: Option<String>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        // Like Prophet, allow replacing the automatic seasonalities.
        if !["daily", "weekly", "yearly"].contains(&name.as_str()) {
            slf.validate_name(&name, Component::Seasonality)?;
        }
        let fourier_order = u32::try_from(fourier_order)
            .ok()
            .and_then(NonZeroU32::new)
            .ok_or_else(|| PyValueError::new_err("Fourier Order must be > 0"))?;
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
    /// :param regressor_predictor: as in Prophet 1.6, `True`, or a dict of
    ///                             `Prophet` options, to forecast the regressor
    ///                             with its own model, fitted with this one.
    ///                             Prediction data can then leave the column
    ///                             out: after the history its values are the
    ///                             forecast's, replacing any given, and the
    ///                             forecast's uncertainty widens the intervals;
    ///                             before, they are the training data's.
    /// :return: the model.
    #[pyo3(signature = (name, prior_scale=None, standardize=None, mode=None, regressor_predictor=None))]
    fn add_regressor<'py>(
        mut slf: PyRefMut<'py, Self>,
        name: String,
        prior_scale: Option<f64>,
        standardize: Option<&Bound<'py, PyAny>>,
        mode: Option<&Bound<'py, PyAny>>,
        regressor_predictor: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        slf.validate_name(&name, Component::Regressor)?;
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
        let mut regressor = Regressor::default()
            .with_mode(mode)
            .with_standardize(standardize);
        if let Some(prior_scale) = prior_scale {
            regressor = regressor.with_prior_scale(positive(prior_scale)?);
        }
        // As in Prophet, any true value but a dict means the default options.
        let spec = match regressor_predictor {
            Some(p) if p.is_truthy()? => Some(p),
            _ => None,
        };
        if let Some(spec) = spec {
            let predictor = Self::new(spec.cast::<PyDict>().ok())?;
            if predictor.mcmc_samples > 0 {
                return Err(PyNotImplementedError::new_err(
                    "a regressor_predictor can't use mcmc_samples yet",
                ));
            }
            regressor = regressor.with_predictor(predictor.inner.opts().clone());
        }
        slf.inner.add_regressor(name, regressor);
        Ok(slf)
    }

    /// Fit the model to historical data.
    ///
    /// :param df: the training data: `ds` and `y` columns, `cap` for logistic
    ///            growth, optionally `floor`, and a column for each regressor
    ///            and seasonality condition.
    /// :param opts: optimizer options, as for `optimize_prophet`, but with the
    ///              defaults of Prophet's CmdStanPy backend: Newton for fewer
    ///              than 100 points and otherwise L-BFGS, `iter=10000`, and
    ///              Newton again if L-BFGS fails; or with
    ///              `mcmc_samples`, sampling options, as in Prophet: `chains`,
    ///              `iter_warmup`, `seed`, `adapt_delta` and `max_treedepth`,
    ///              and `disperse_starts` and `rescue_chains`, as for
    ///              `ProphetBackend.sampling`; CmdStanPy's run options, such
    ///              as `show_progress`, are ignored.
    /// :return: the model.
    /// :raises RuntimeError: if the optimization or sampling fails.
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
        // With `mcmc_samples`, the options are for sampling, as in Prophet.
        let (optimize, sample) = if slf.mcmc_samples > 0 {
            let (sample, rest) = sample_opts(slf.mcmc_samples, opts)?;
            if let Some((key, _)) = rest.first() {
                return Err(PyTypeError::new_err(format!(
                    "fit() got an unexpected keyword argument '{key}'"
                )));
            }
            (OptimizeOpts::default(), Some(sample))
        } else {
            (optimize_opts("fit", opts)?, None)
        };
        let ds = timestamps(&df.get_item("ds")?)?;
        let y = column(df, "y")?;
        // Like Prophet, use the holidays of the years with data.
        let years_with_data = ds
            .iter()
            .zip(&y)
            .filter_map(|(&ds, y)| (!y.is_nan()).then_some(ds))
            .collect::<Vec<_>>();
        if let Some(holidays) = slf.holidays_for(&years_with_data)? {
            slf.inner.opts_mut().holidays = holidays;
        }
        let mut data = TrainingData::new(ds, y).map_err(prophet_error)?;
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
        py.detach(|| match sample {
            Some(sample) => inner.fit_mcmc(data, sample),
            None => inner.fit(data, optimize),
        })
        .map_err(prophet_error)?;
        slf.dataframe = is_dataframe(df)?;
        if let Some(samples) = slf.inner.samples() {
            warn_of_problems(py, samples)?;
        }
        Ok(slf)
    }

    /// Predict using the fitted model.
    ///
    /// :param df: the dates to predict for, in a `ds` column, with `cap`,
    ///            `floor`, regressor and condition columns as in training,
    ///            though those of regressors with a `regressor_predictor`
    ///            can be left out. Defaults to the training data.
    /// :return: Prophet's forecast columns, in its order: `ds` as
    ///          `datetime64[s]`; `yhat` and `trend`, with `yhat_lower`,
    ///          `yhat_upper`, `trend_lower` and `trend_upper` unless
    ///          `uncertainty_samples` is 0; `cap` and `floor` if given; and
    ///          `additive_terms`, `multiplicative_terms`, each seasonality,
    ///          holiday and regressor, `holidays` for all the holidays and
    ///          `extra_regressors_additive` and `extra_regressors_multiplicative`
    ///          for the regressors of each mode, with `_lower` and `_upper`
    ///          bounds unless `uncertainty_samples` is 0. A pandas DataFrame
    ///          if `df` is one, or without `df` if `fit` was given one, and
    ///          otherwise a dict of numpy arrays.
    /// :raises RuntimeError: if the model hasn't been fitted, or `df` is
    ///                       left out and the model was loaded without its history.
    #[pyo3(signature = (df=None))]
    fn predict<'py>(
        slf: PyRef<'py, Self>,
        df: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let dataframe = match df {
            Some(df) => is_dataframe(df)?,
            None => slf.dataframe,
        };
        let data = df.map(|df| slf.prediction_data(df)).transpose()?;
        let holidays = match &data {
            Some(data) => slf.holidays_for(&data.ds)?,
            None => None,
        };
        let inner = &slf.inner;
        let predictions = match holidays {
            // The model has the country's holidays for the training years:
            // predict with a copy that has them for the years being predicted.
            // ponytail: copies the model's training data on each predict;
            // pass the holidays to `predict` if that shows up in profiles.
            Some(holidays) => {
                let mut model = inner.clone();
                model.opts_mut().holidays = holidays;
                py.detach(|| model.predict(data))
            }
            None => py.detach(|| inner.predict(data)),
        }
        .map_err(prophet_error)?;

        // The columns of Prophet's forecast, in its order: `ds`, `trend`,
        // `cap` and `floor`, the bounds of `yhat` and `trend`, the
        // components by name, each with its bounds, and `yhat`.
        let out = PyDict::new(py);
        let ds = predictions.ds.to_pyarray(py);
        out.set_item("ds", ds.call_method1("astype", ("datetime64[s]",))?)?;
        out.set_item("trend", predictions.trend.point.to_pyarray(py))?;
        if let Some(cap) = &predictions.cap {
            out.set_item("cap", cap.to_pyarray(py))?;
        }
        if let Some(floor) = &predictions.floor {
            out.set_item("floor", floor.to_pyarray(py))?;
        }
        for (name, p) in [("yhat", &predictions.yhat), ("trend", &predictions.trend)] {
            if let (Some(lower), Some(upper)) = (&p.lower, &p.upper) {
                out.set_item(format!("{name}_lower"), lower.to_pyarray(py))?;
                out.set_item(format!("{name}_upper"), upper.to_pyarray(py))?;
            }
        }
        let totals = [
            ("additive_terms", Some(predictions.additive)),
            ("multiplicative_terms", Some(predictions.multiplicative)),
            ("holidays", predictions.holidays_total),
            (
                "extra_regressors_additive",
                predictions.extra_regressors_additive,
            ),
            (
                "extra_regressors_multiplicative",
                predictions.extra_regressors_multiplicative,
            ),
        ];
        let mut components = totals
            .into_iter()
            .filter_map(|(name, p)| Some((name.to_string(), p?)))
            .chain(predictions.seasonalities)
            .chain(predictions.holidays)
            .chain(predictions.regressors)
            .collect::<Vec<_>>();
        // Prophet sorts them by name, but lists `additive_terms` or
        // `multiplicative_terms` last when no component has that mode.
        components.sort_by_key(|(name, _)| {
            let empty = match name.as_str() {
                "additive_terms" => !slf.inner.has_components(FeatureMode::Additive),
                "multiplicative_terms" => !slf.inner.has_components(FeatureMode::Multiplicative),
                _ => false,
            };
            (empty, name.clone())
        });
        // Like Prophet, give the components bounds when there are
        // uncertainty samples; they're the point estimates, as the
        // components' coefficients are point estimates.
        let bounds = slf.inner.opts().uncertainty_samples > 0;
        for (name, p) in components {
            out.set_item(&name, p.point.to_pyarray(py))?;
            let (lower, upper) = match (p.lower, p.upper) {
                (Some(lower), Some(upper)) => (lower, upper),
                _ if bounds => (p.point.clone(), p.point),
                _ => continue,
            };
            out.set_item(format!("{name}_lower"), lower.to_pyarray(py))?;
            out.set_item(format!("{name}_upper"), upper.to_pyarray(py))?;
        }
        out.set_item("yhat", predictions.yhat.point.to_pyarray(py))?;
        // A model fitted to a DataFrame may be loaded where pandas isn't
        // installed: it then forecasts in arrays.
        if dataframe {
            if let Ok(pandas) = py.import("pandas") {
                return pandas.getattr("DataFrame")?.call1((out,));
            }
        }
        Ok(out.into_any())
    }

    /// The dates of the training data, sorted and each once, including those
    /// without a value, as in Prophet.
    ///
    /// A pandas Series named `ds` if `fit` was given a DataFrame, and
    /// otherwise a numpy `datetime64[s]` array; `None` if the model hasn't
    /// been fitted, or was loaded without its history.
    #[getter]
    fn history_dates<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        let Some(dates) = self.history_dates_array(py)? else {
            return Ok(None);
        };
        future_dates(py)?
            .getattr("history_dates")?
            .call1((dates, self.dataframe))
            .map(Some)
    }

    /// Make a table of the dates to forecast, as Prophet does: `periods`
    /// dates after the last training date, `freq` apart, after the training
    /// dates if `include_history`.
    ///
    /// :param periods: the number of dates to forecast.
    /// :param freq: a pandas frequency, such as `"D"`, `"h"` or `"MS"`, or
    ///              `None` to infer it from the training dates. Without
    ///              pandas, only fixed ones, such as `"D"` or `"15min"`, work.
    /// :param include_history: whether to start with the training dates.
    /// :return: a DataFrame with a `ds` column if `fit` was given a
    ///          DataFrame, and otherwise a dict with a `ds` array.
    /// :raises RuntimeError: if the model hasn't been fitted, or was loaded
    ///                       without its history.
    #[pyo3(
        signature = (periods, freq = daily(), include_history = true),
        text_signature = "(self, periods, freq='D', include_history=True)"
    )]
    fn make_future_dataframe<'py>(
        &self,
        py: Python<'py>,
        periods: Bound<'py, PyAny>,
        freq: Py<PyAny>,
        include_history: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let Some(dates) = self.history_dates_array(py)? else {
            return Err(PyRuntimeError::new_err(if self.inner.is_fitted() {
                "the model was loaded without its history, which make_future_dataframe needs"
            } else {
                "Model has not been fit."
            }));
        };
        future_dates(py)?.getattr("make_future_dataframe")?.call1((
            dates,
            self.dataframe,
            periods,
            freq,
            include_history,
        ))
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
            strip_history(&mut value);
            // And the regressors' models'.
            if let Some(models) = value
                .get_mut("regressor_predictors")
                .and_then(|m| m.as_object_mut())
            {
                models.values_mut().for_each(strip_history);
            }
        }
        // The constructor's holiday rows are kept for `add_country_holidays`.
        if let Some(fields) = value.as_object_mut() {
            if let Some(country) = &self.country_holidays {
                fields.insert("country_holidays".to_string(), country.as_str().into());
            }
            if !self.holiday_rows.is_empty() {
                let rows = serde_json::to_value(&self.holiday_rows)
                    .map_err(|e| PyValueError::new_err(e.to_string()))?;
                fields.insert("holiday_rows".to_string(), rows);
            }
            if self.mcmc_samples > 0 {
                fields.insert("mcmc_samples".to_string(), self.mcmc_samples.into());
            }
            if self.dataframe {
                fields.insert("dataframe".to_string(), true.into());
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
        let invalid = |e: serde_json::Error| {
            PyValueError::new_err(format!("invalid Prophet model JSON: {e}"))
        };
        let mut value: serde_json::Value = serde_json::from_str(json).map_err(invalid)?;
        let mut take = |key: &str| value.as_object_mut().and_then(|fields| fields.remove(key));
        let country_holidays = take("country_holidays")
            .map(serde_json::from_value)
            .transpose()
            .map_err(invalid)?;
        let holiday_rows = take("holiday_rows")
            .map(serde_json::from_value)
            .transpose()
            .map_err(invalid)?
            .unwrap_or_default();
        let mcmc_samples = take("mcmc_samples")
            .map(serde_json::from_value)
            .transpose()
            .map_err(invalid)?
            .unwrap_or_default();
        let dataframe = take("dataframe")
            .map(serde_json::from_value)
            .transpose()
            .map_err(invalid)?
            .unwrap_or_default();
        Ok(Self {
            inner: serde_json::from_value(value).map_err(invalid)?,
            fit_called: false,
            dataframe,
            country_holidays,
            holiday_rows,
            mcmc_samples,
        })
    }
}

/// A model's regressor and condition columns.
type ExtraColumns = (HashMap<String, Vec<f64>>, HashMap<String, Vec<bool>>);

impl Prophet {
    /// The training dates as a numpy `datetime64[s]` array, if the model has them.
    fn history_dates_array<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        self.inner
            .history_dates()
            .map(|dates| {
                dates
                    .to_pyarray(py)
                    .call_method1("astype", ("datetime64[s]",))
            })
            .transpose()
    }

    /// With country holidays, the holidays given to the constructor plus the
    /// country's holidays in the years of `ds`.
    fn holidays_for(&self, ds: &[i64]) -> PyResult<Option<HashMap<String, Holiday>>> {
        let Some(country) = &self.country_holidays else {
            return Ok(None);
        };
        let mut rows = self.holiday_rows.clone();
        rows.extend(Python::attach(|py| country_holiday_rows(py, country, ds))?);
        holidays(&rows, *self.inner.opts().holidays_prior_scale).map(Some)
    }

    /// Check a component's name as Prophet's `validate_column_name` does,
    /// since `predict` returns each component in a column of that name.
    fn validate_name(&self, name: &str, component: Component) -> PyResult<()> {
        validate_reserved(name)?;
        if let Some(country) = self.country_holidays.as_deref() {
            if component != Component::Holiday
                && Python::attach(|py| country_holiday_names(py, country))?.contains(name)
            {
                return Err(PyValueError::new_err(format!(
                    "Name '{name}' is a holiday name in {country}."
                )));
            }
        }
        let used_for = if component != Component::Holiday
            && self.holiday_rows.iter().any(|row| row.holiday == name)
        {
            "a holiday"
        } else if component != Component::Seasonality
            && self.inner.seasonality_names().any(|n| n == name)
        {
            "a seasonality"
        } else if component != Component::Regressor
            && self.inner.regressor_names().any(|n| n == name)
        {
            "an added regressor"
        } else {
            return Ok(());
        };
        Err(PyValueError::new_err(format!(
            "Name '{name}' already used for {used_for}."
        )))
    }

    /// The data to predict from `df`.
    fn prediction_data(&self, df: &Bound<'_, PyAny>) -> PyResult<PredictionData> {
        let mut data = PredictionData::new(timestamps(&df.get_item("ds")?)?);
        if let Some(cap) = optional_column(df, "cap")? {
            data = data.with_cap(cap).map_err(prophet_error)?;
        }
        if let Some(floor) = optional_column(df, "floor")? {
            data = data.with_floor(floor).map_err(prophet_error)?;
        }
        let (regressors, conditions) = self.extra_columns(df)?;
        data.with_regressors(regressors)
            .and_then(|d| d.with_seasonality_conditions(conditions))
            .map_err(prophet_error)
    }

    /// The regressor and condition columns the model needs from `df`.
    fn extra_columns(&self, df: &Bound<'_, PyAny>) -> PyResult<ExtraColumns> {
        // A missing column is for the model to report: one forecast by its
        // own model can be left out.
        let regressors = self
            .inner
            .regressor_names()
            .filter_map(|name| {
                optional_column(df, name)
                    .map(|col| col.map(|col| (name.to_string(), col)))
                    .transpose()
            })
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

/// Remove the training data from a serialized model.
fn strip_history(model: &mut serde_json::Value) {
    if let Some(fields) = model.as_object_mut() {
        fields.remove("history");
        fields.remove("history_dates");
    }
    // The fitted trend at each training point; predicting doesn't use it.
    if let Some(trend) = model.pointer_mut("/optimized/trend") {
        *trend = serde_json::Value::Array(vec![]);
    }
}

/// Whether `df` is a pandas DataFrame, without importing pandas if the
/// program hasn't.
fn is_dataframe(df: &Bound<'_, PyAny>) -> PyResult<bool> {
    let pandas = df
        .py()
        .import("sys")?
        .getattr("modules")?
        .call_method1("get", ("pandas",))?;
    if pandas.is_none() {
        return Ok(false);
    }
    df.is_instance(&pandas.getattr("DataFrame")?)
}

/// Read Prophet's `(start, end)` form of `changepoint_range`, as seconds
/// since the epoch, with Prophet's checks.
fn changepoint_window(window: &Bound<'_, PyTuple>) -> PyResult<(i64, i64)> {
    if window.len() != 2 {
        return Err(PyValueError::new_err(
            "changepoint_range tuple must be (start, end)",
        ));
    }
    let py = window.py();
    let numpy = py.import("numpy")?;
    let seconds = |date: Bound<'_, PyAny>| -> PyResult<i64> {
        // pandas and NumPy would read a number as an offset from the epoch.
        if date.is_instance_of::<PyInt>() || date.is_instance_of::<PyFloat>() {
            return Err(PyValueError::new_err(
                "changepoint_range tuple must contain dates, not numbers",
            ));
        }
        let invalid = || PyValueError::new_err("changepoint_range tuple must contain valid dates");
        // Parse as Prophet does, with pandas: NumPy alone would silently
        // convert a string's timezone to UTC.
        let date = match py.import("pandas") {
            Ok(pandas) => pandas
                .call_method1("Timestamp", (date,))
                .map_err(|_| invalid())?,
            Err(_) => date,
        };
        if date.getattr("tzinfo").is_ok_and(|tz| !tz.is_none()) {
            return Err(PyValueError::new_err(
                "changepoint_range dates must not have a timezone",
            ));
        }
        let date = numpy
            .call_method1("datetime64", (date, "s"))
            .map_err(|_| invalid())?;
        if numpy.call_method1("isnat", (&date,))?.is_truthy()? {
            return Err(invalid());
        }
        date.call_method1("astype", ("int64",))?.extract()
    };
    let (start, end) = (seconds(window.get_item(0)?)?, seconds(window.get_item(1)?)?);
    if start >= end {
        return Err(PyValueError::new_err(
            "changepoint_range start must be before its end",
        ));
    }
    Ok((start, end))
}

/// Reject a component name Prophet reserves.
fn validate_reserved(name: &str) -> PyResult<()> {
    const RESERVED: [&str; 11] = [
        "trend",
        "additive_terms",
        "daily",
        "weekly",
        "yearly",
        "holidays",
        "zeros",
        "extra_regressors_additive",
        "yhat",
        "extra_regressors_multiplicative",
        "multiplicative_terms",
    ];
    if name.contains("_delim_") {
        return Err(PyValueError::new_err("Name cannot contain \"_delim_\""));
    }
    let base = name
        .strip_suffix("_lower")
        .or_else(|| name.strip_suffix("_upper"))
        .unwrap_or(name);
    if RESERVED.contains(&base)
        || ["ds", "y", "cap", "floor", "y_scaled", "cap_scaled"].contains(&name)
    {
        return Err(PyValueError::new_err(format!("Name '{name}' is reserved.")));
    }
    Ok(())
}

/// The rows of a Prophet `holidays` table, validated as Prophet does.
fn holiday_rows_from(df: &Bound<'_, PyAny>) -> PyResult<Vec<HolidayRow>> {
    if !(df.contains("ds")? && df.contains("holiday")?) {
        return Err(PyValueError::new_err(
            "holidays must be a DataFrame with \"ds\" and \"holiday\" columns.",
        ));
    }
    let ds = timestamps(&df.get_item("ds")?)?;
    let names = df
        .get_item("holiday")?
        .try_iter()?
        .map(|name| {
            let name = name?;
            name.extract::<String>().map_err(|_| {
                if name.is_none() || name.extract::<f64>().is_ok_and(f64::is_nan) {
                    PyValueError::new_err("Found a NaN in holidays dataframe.")
                } else {
                    PyTypeError::new_err("holiday names must be strings")
                }
            })
        })
        .collect::<PyResult<Vec<_>>>()?;
    let n = names.len();
    let windows = match (
        optional_column(df, "lower_window")?,
        optional_column(df, "upper_window")?,
    ) {
        (None, None) => vec![(0.0, 0.0); n],
        (Some(lower), Some(upper)) => {
            if lower.iter().chain(&upper).any(|x| x.is_nan()) {
                return Err(PyValueError::new_err("Found a NaN in holidays dataframe."));
            }
            if lower.iter().any(|&x| x > 0.0) {
                return Err(PyValueError::new_err("Holiday lower_window should be <= 0"));
            }
            if upper.iter().any(|&x| x < 0.0) {
                return Err(PyValueError::new_err("Holiday upper_window should be >= 0"));
            }
            lower.into_iter().zip(upper).collect()
        }
        _ => {
            return Err(PyValueError::new_err(
                "Holidays must have both lower_window and upper_window, or neither",
            ))
        }
    };
    let prior_scales = match optional_column(df, "prior_scale")? {
        Some(scales) => scales.into_iter().map(Some).collect(),
        None => vec![None; n],
    };
    if [ds.len(), windows.len(), prior_scales.len()]
        .iter()
        .any(|&len| len != n)
    {
        return Err(PyValueError::new_err(
            "holidays columns must all have the same length",
        ));
    }
    Ok(names
        .into_iter()
        .zip(ds)
        .zip(windows.into_iter().zip(prior_scales))
        .map(|((holiday, ds), ((lower, upper), prior_scale))| {
            // Like Prophet, a missing window is no window.
            let (lower_window, upper_window) = if lower.is_nan() || upper.is_nan() {
                (0, 0)
            } else {
                (lower as i32, upper as i32)
            };
            HolidayRow {
                holiday,
                ds,
                lower_window,
                upper_window,
                prior_scale: prior_scale.filter(|x| !x.is_nan()),
            }
        })
        .collect())
}

/// Group the rows of a `holidays` table into holidays, as Prophet does.
fn holidays(rows: &[HolidayRow], default_prior_scale: f64) -> PyResult<HashMap<String, Holiday>> {
    let mut holidays: HashMap<&str, (Vec<HolidayOccurrence>, f64)> = HashMap::new();
    for row in rows {
        let prior_scale = row.prior_scale.unwrap_or(default_prior_scale);
        let (occurrences, scale) = holidays
            .entry(&row.holiday)
            .or_insert_with(|| (Vec::new(), prior_scale));
        if *scale != prior_scale {
            return Err(PyValueError::new_err(format!(
                "Holiday {:?} does not have consistent prior scale specification.",
                row.holiday
            )));
        }
        occurrences.push(HolidayOccurrence::for_day(row.ds).with_window(
            row.lower_window.unsigned_abs(),
            row.upper_window.unsigned_abs(),
        ));
    }
    holidays
        .into_iter()
        .map(|(name, (occurrences, prior_scale))| {
            let prior_scale = prior_scale
                .try_into()
                .map_err(|_| PyValueError::new_err("Prior scale must be > 0"))?;
            Ok((
                name.to_string(),
                Holiday::new(occurrences).with_prior_scale(prior_scale),
            ))
        })
        .collect()
}

/// Python code that lists a country's holidays, as Prophet's `make_holidays_df` does.
const COUNTRY_HOLIDAYS: &CStr = cr#"
import numpy as np


def holidays_in(country, years):
    import holidays

    # As in Prophet, for compatibility with "TU" for Turkey.
    country = {"TU": "TR"}.get(country, country)
    if not hasattr(holidays, country):
        raise AttributeError(f"Holidays in {country} are not currently supported!")
    return getattr(holidays, country)(expand=False, language="en_US", years=years)


def country_holidays(country, ds):
    days = np.asarray(ds, dtype="datetime64[s]").astype("datetime64[Y]")
    years = (np.unique(days).astype("int64") + 1970).tolist()
    country_holidays = holidays_in(country, years)
    return [
        (name, int(np.datetime64(day, "s").astype("int64")))
        for day in country_holidays
        for name in country_holidays.get_list(day)
    ]


def holiday_names(country):
    # The years of Prophet's `get_holiday_names`.
    country_holidays = holidays_in(country, range(1995, 2045))
    return {name for day in country_holidays for name in country_holidays.get_list(day)}
"#;

fn country_holidays_module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    PyModule::from_code(
        py,
        COUNTRY_HOLIDAYS,
        c"augurs/country_holidays.py",
        c"augurs._country_holidays",
    )
}

/// The names of a country's holidays in any year Prophet checks other
/// components' names against, from the `holidays` package.
fn country_holiday_names(py: Python<'_>, country: &str) -> PyResult<HashSet<String>> {
    country_holidays_module(py)?
        .getattr("holiday_names")?
        .call1((country,))?
        .extract()
}

/// A country's holidays in the years of `ds`, from the `holidays` package.
fn country_holiday_rows(py: Python<'_>, country: &str, ds: &[i64]) -> PyResult<Vec<HolidayRow>> {
    let rows: Vec<(String, i64)> = country_holidays_module(py)?
        .getattr("country_holidays")?
        .call1((country, ds.to_vec()))?
        .extract()?;
    Ok(rows
        .into_iter()
        .map(|(holiday, ds)| HolidayRow {
            holiday,
            ds,
            lower_window: 0,
            upper_window: 0,
            prior_scale: None,
        })
        .collect())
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

const SUBSECOND: &str =
    "found a timestamp with a fraction of a second: augurs' Prophet works in whole seconds";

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
            // augurs keeps whole seconds: refuse a fraction rather than drop it.
            let seconds = array.call_method1("astype", ("datetime64[s]",))?;
            if array.call_method1("__ne__", (&seconds,))?.call_method0("any")?.extract()? {
                return Err(PyValueError::new_err(SUBSECOND));
            }
            array = seconds.call_method1("astype", ("int64",))?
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
        Error::MissingRegressor(name) => {
            PyValueError::new_err(format!("Regressor '{name}' missing from dataframe"))
        }
        Error::NaNValue { column } => {
            PyValueError::new_err(format!("Found NaN in column '{column}'"))
        }
        Error::OptimizationFailed(_)
        | Error::ModelNotFit
        | Error::MissingHistory
        | Error::OutdatedHolidays => PyRuntimeError::new_err(e.to_string()),
        _ => PyValueError::new_err(e.to_string()),
    }
}

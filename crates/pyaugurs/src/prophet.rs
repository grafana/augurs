//! Bindings for the Prophet model's optimizer.

use numpy::{AllowTypeChange, PyArrayLike1, PyArrayLike2, ToPyArray};
use pyo3::{
    exceptions::{PyKeyError, PyRuntimeError, PyTypeError, PyValueError},
    prelude::*,
    types::PyDict,
};

use augurs_prophet::{
    optimizer::{Data, InitialParams, OptimizeOpts},
    Algorithm, NativeOptimizer, Optimizer, PositiveFloat, TrendIndicator,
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
    let opts = optimize_opts(opts)?;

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

fn optimize_opts(kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<OptimizeOpts> {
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
                    "optimize_prophet() got an unexpected keyword argument '{key}'"
                )))
            }
        }
    }
    Ok(opts)
}

//! A pure Rust optimizer for the Prophet model.
//!
//! [`NativeOptimizer`] finds essentially the same point estimate as running Stan's
//! `optimize` method on the Prophet Stan model, without needing Stan.
//!
//! The Prophet model never changes, so rather than relying on Stan's automatic
//! differentiation this module evaluates the model's log density and its
//! gradient directly, then maximizes it using a port of Stan's L-BFGS
//! implementation: the same line search, default settings and convergence
//! criteria. Stan's Newton optimizer, which Python Prophet uses for short
//! series, is ported too.
//!
//! As in Stan, `sigma_obs` is optimized on the log scale, and the Jacobian
//! adjustment for that transform is only included if [`OptimizeOpts::jacobian`]
//! is `true`.

use std::collections::VecDeque;

use crate::optimizer::{
    Algorithm, Data, Error, InitialParams, OptimizeOpts, OptimizedParams, Optimizer, TrendIndicator,
};

/// An [`Optimizer`] for the Prophet model written in pure Rust.
///
/// This has no dependencies beyond this crate, works on every target
/// (including WebAssembly), and is much smaller and faster than the
/// Stan-based optimizers, while finding essentially the same optimum.
///
/// The L-BFGS (the default) and Newton algorithms are implemented, ported
/// from Stan. If BFGS is requested a warning is logged and L-BFGS is used.
///
/// With a logistic trend and only additive features, L-BFGS doesn't
/// optimize the seasonality, holiday and regressor coefficients (`beta`)
/// itself: each evaluation solves for the coefficients that are optimal
/// given the trend, which is a small linear system. On long series that
/// needs several times fewer iterations, where Stan often stops at its
/// iteration limit, but it means L-BFGS takes different steps from Stan's
/// for these models, and that the initial `beta` is not used.
///
/// Results match Stan's closely but not exactly. L-BFGS amplifies rounding
/// differences on Prophet's objective, whose Laplace prior on the changepoints
/// is not smooth, so even different builds of Stan disagree slightly about
/// the optimum. Predictions typically differ by well under 1% of the range
/// of the data.
///
/// # Example
///
/// ```
/// use augurs_prophet::{NativeOptimizer, Prophet, TrainingData};
///
/// let ds = vec![
///     1704067200, 1704871384, 1705675569, 1706479753, 1707283938, 1708088123, 1708892307,
///     1709696492, 1710500676, 1711304861, 1712109046, 1712913230, 1713717415,
/// ];
/// let y = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0];
/// let data = TrainingData::new(ds, y.clone()).unwrap();
///
/// let mut prophet = Prophet::new(Default::default(), NativeOptimizer::new());
/// prophet.fit(data, Default::default()).unwrap();
/// let predictions = prophet.predict(None).unwrap();
/// assert_eq!(predictions.yhat.point.len(), y.len());
/// ```
#[derive(Debug, Clone, Copy, Default)]
pub struct NativeOptimizer;

impl NativeOptimizer {
    /// Create a new `NativeOptimizer`.
    pub fn new() -> Self {
        Self
    }
}

impl Optimizer for NativeOptimizer {
    fn optimize(
        &self,
        init: &InitialParams,
        data: &Data,
        opts: &OptimizeOpts,
    ) -> Result<OptimizedParams, Error> {
        optimize(init, data, opts, true)
    }
}

/// See [`NativeOptimizer::optimize`]. `beta` is solved for exactly, where
/// that's possible, only if `solve_beta`.
fn optimize(
    init: &InitialParams,
    data: &Data,
    opts: &OptimizeOpts,
    solve_beta: bool,
) -> Result<OptimizedParams, Error> {
    {
        if opts.algorithm == Some(Algorithm::Bfgs) {
            tracing::warn!("NativeOptimizer does not implement BFGS; using L-BFGS instead");
        }
        let mut model = Model::new(data, opts.jacobian.unwrap_or(false))?;
        let inputs = &model.inputs;
        if init.delta.len() != inputs.n_changepoints || init.beta.len() != inputs.n_regressors {
            return Err(Error::string(format!(
                "initial parameters have {} deltas and {} betas, expected {} and {}",
                init.delta.len(),
                init.beta.len(),
                inputs.n_changepoints,
                inputs.n_regressors,
            )));
        }
        let mut x0 = Vec::with_capacity(inputs.n_params());
        x0.extend([init.k, init.m]);
        x0.extend_from_slice(&init.delta);
        x0.extend_from_slice(&init.beta);
        x0.push(f64::from(init.sigma_obs).ln());

        let settings = Settings::new(opts);
        let newton_ = opts.algorithm == Some(Algorithm::Newton);
        let (beta_start, n_params) = (DELTA + inputs.n_changepoints, inputs.n_params());
        let solved = if solve_beta && !newton_ && model.solve_beta() {
            // Optimize the other parameters, with `beta` at its optimum for
            // each, so the full parameter vector `x` changes with `z`.
            let not_beta = |i: usize| i < beta_start || i == n_params - 1;
            let z0 = (0..n_params)
                .filter(|&i| not_beta(i))
                .map(|i| x0[i])
                .collect();
            let mut x = x0.clone();
            let mut grad = vec![0.0; n_params];
            let mut func = |z: &[f64], gz: &mut [f64]| {
                x[..beta_start].copy_from_slice(&z[..beta_start]);
                x[n_params - 1] = z[beta_start];
                let f = model.eval_solving_beta(&mut x, &mut grad)?;
                gz[..beta_start].copy_from_slice(&grad[..beta_start]);
                gz[beta_start] = grad[n_params - 1];
                Some(f)
            };
            let result = minimize(&mut func, z0, &settings).and_then(|z| {
                // Leave `x` at the optimum.
                func(&z, &mut vec![0.0; z.len()])
                    .ok_or_else(|| Error::static_str("log density is not finite at the optimum"))
            });
            match result {
                Ok(_) => Some(x),
                // Solving for `beta` fails where the system is singular in
                // floating point, which optimizing `beta` tolerates.
                Err(e) => {
                    tracing::debug!("solving for beta failed ({e}); optimizing it instead");
                    None
                }
            }
        } else {
            None
        };
        let x = match solved {
            Some(x) => x,
            None => {
                let mut func = |x: &[f64], g: &mut [f64]| model.eval(x, g);
                if newton_ {
                    newton(&mut func, x0, settings.max_iter)?
                } else {
                    minimize(&mut func, x0, &settings)?
                }
            }
        };

        let model = model.inputs;
        let p = model.unpack(&x);
        let sigma_obs = p.log_sigma.exp();
        Ok(OptimizedParams {
            k: p.k,
            m: p.m,
            sigma_obs: sigma_obs.try_into().map_err(|_| {
                Error::string(format!(
                    "optimization produced invalid sigma_obs {sigma_obs}"
                ))
            })?,
            delta: p.delta.to_vec(),
            beta: p.beta.to_vec(),
            trend: model.trend(&p),
        })
    }
}

// ---------------------------------------------------------------------------
// The model.
// ---------------------------------------------------------------------------

/// Index of `k` in the parameter vector.
const K: usize = 0;
/// Index of `m` in the parameter vector.
const M: usize = 1;
/// Index of the first `delta` in the parameter vector.
const DELTA: usize = 2;

/// The Prophet Stan model (see `prophet.stan`), specialised to its data.
///
/// The parameter vector is laid out as
/// `[k, m, delta[0..S], beta[0..K], log(sigma_obs)]`.
///
/// The trend is piecewise: segment `c` holds the points with exactly `c`
/// changepoints at or before them. Since a point's segment never decreases
/// (see `get_changepoint_matrix` in the Stan model), each segment is a
/// contiguous range of points. Rather than build Stan's dense `T x S`
/// changepoint matrix, each evaluation computes each segment's rate and
/// offset with running sums.
///
/// The likelihood is evaluated in one of two ways:
///
/// - If the mean is linear in the parameters (a linear or flat trend and no
///   multiplicative features) the residual sum of squares is a quadratic
///   function of them, computed in `O(P^2)` from a QR decomposition of the
///   design matrix, where `P` is the number of parameters. This is the
///   default Prophet configuration.
/// - Otherwise it costs `O(T * K + S)` per evaluation.
#[derive(Debug)]
struct Model<'a> {
    inputs: Inputs<'a>,
    likelihood: Likelihood,
}

/// The data, and things derived from it which don't change between evaluations.
#[derive(Debug)]
struct Inputs<'a> {
    y: &'a [f64],
    t: &'a [f64],
    cap: &'a [f64],
    t_change: &'a [f64],
    /// `segment_start[c]..segment_start[c + 1]` are the points in segment `c`.
    segment_start: Vec<usize>,
    /// `1 / sigmas^2`, the precision of each `beta`'s prior.
    beta_precision: Vec<f64>,
    inv_tau: f64,
    trend_indicator: TrendIndicator,
    jacobian: bool,
    n_changepoints: usize,
    n_regressors: usize,
}

/// How to evaluate the likelihood.
#[derive(Debug)]
enum Likelihood {
    /// The mean is `D * theta` for a fixed design matrix `D`, where `theta` is
    /// every parameter except `log(sigma_obs)`. With the (thin) QR
    /// decomposition `D = Q * R`, the residual sum of squares is
    /// `c0 + |z - R * theta|^2` where `z = Q' * y`, and `c0` is the squared
    /// norm of the part of `y` orthogonal to the columns of `D`.
    ///
    /// Both terms are sums of squares, so this loses no precision to
    /// cancellation, and it holds even if `D` is rank deficient.
    Projected(Projected),
    /// Compute the mean at every point.
    Direct(Direct),
}

/// Data and scratch space for evaluating the likelihood directly.
#[derive(Debug)]
struct Direct {
    /// The additive regressors `X[:, k] * s_a[k]` that aren't all zero, as `(k, column)`.
    additive: Vec<(usize, Vec<f64>)>,
    /// The multiplicative regressors `X[:, k] * s_m[k]` that aren't all zero, as `(k, column)`.
    multiplicative: Vec<(usize, Vec<f64>)>,
    /// Scratch space: `X_sa * beta`, then d(rss / (2 sigma^2))/d(X_sa * beta).
    xa: Vec<f64>,
    /// Scratch space: `X_sm * beta`, then d(rss / (2 sigma^2))/d(X_sm * beta).
    xm: Vec<f64>,
    /// `X_sa' X_sa`, row-major `K x K`, if `beta` is solved for: see
    /// [`Model::solve_beta`].
    gram: Option<Vec<f64>>,
}

/// A view of the parameter vector.
struct Params<'a> {
    k: f64,
    m: f64,
    delta: &'a [f64],
    beta: &'a [f64],
    log_sigma: f64,
}

/// The growth rate and offset of each trend segment.
///
/// For linear trends, segment `c` is `rate[c] * t + offset[c]`.
/// For logistic trends, it is `cap * inv_logit(rate[c] * (t - offset[c]))`.
/// For flat trends, it is `offset[0]`.
struct Segments {
    rate: Vec<f64>,
    offset: Vec<f64>,
}

fn usize_from(name: &str, value: i32) -> Result<usize, Error> {
    usize::try_from(value).map_err(|_| Error::string(format!("{name} must not be negative")))
}

fn check_len(name: &str, actual: usize, expected: usize) -> Result<(), Error> {
    if actual == expected {
        Ok(())
    } else {
        Err(Error::string(format!(
            "{name} has length {actual}, expected {expected}"
        )))
    }
}

impl<'a> Model<'a> {
    fn new(data: &'a Data, jacobian: bool) -> Result<Self, Error> {
        let n = usize_from("T", data.T)?;
        let n_changepoints = usize_from("S", data.S)?;
        let n_regressors = usize_from("K", data.K)?;
        if n_regressors == 0 {
            return Err(Error::static_str("K must be at least 1"));
        }
        check_len("y", data.y.len(), n)?;
        check_len("t", data.t.len(), n)?;
        check_len("cap", data.cap.len(), n)?;
        check_len("X", data.X.len(), n * n_regressors)?;
        check_len("t_change", data.t_change.len(), n_changepoints)?;
        check_len("s_a", data.s_a.len(), n_regressors)?;
        check_len("s_m", data.s_m.len(), n_regressors)?;
        check_len("sigmas", data.sigmas.len(), n_regressors)?;
        if data.y.iter().any(|y| !y.is_finite()) {
            return Err(Error::static_str(
                "y must not contain NaN or infinite values",
            ));
        }

        // Mirrors `get_changepoint_matrix` in the Stan model.
        let mut segment_start = vec![0; n_changepoints + 2];
        let mut c = 0;
        for (i, &t) in data.t.iter().enumerate() {
            while c < n_changepoints && t >= data.t_change[c] {
                c += 1;
                segment_start[c] = i;
            }
        }
        for s in &mut segment_start[c + 1..] {
            *s = n;
        }

        let column = |k: usize, scale: f64| -> Vec<f64> {
            data.X
                .iter()
                .skip(k)
                .step_by(n_regressors)
                .map(|x| x * scale)
                .collect()
        };
        let columns = |indicators: &[i32]| -> Vec<(usize, Vec<f64>)> {
            indicators
                .iter()
                .enumerate()
                .filter(|(_, &s)| s != 0)
                .map(|(k, &s)| (k, column(k, f64::from(s))))
                .filter(|(_, col)| col.iter().any(|&x| x != 0.0))
                .collect()
        };
        let additive = columns(&data.s_a);
        let multiplicative = columns(&data.s_m);

        let inputs = Inputs {
            y: &data.y,
            t: &data.t,
            cap: &data.cap,
            t_change: &data.t_change,
            segment_start,
            beta_precision: data.sigmas.iter().map(|s| 1.0 / (**s * **s)).collect(),
            inv_tau: 1.0 / *data.tau,
            trend_indicator: data.trend_indicator,
            jacobian,
            n_changepoints,
            n_regressors,
        };
        let linear = matches!(
            data.trend_indicator,
            TrendIndicator::Linear | TrendIndicator::Flat
        );
        let likelihood = if linear && multiplicative.is_empty() {
            Likelihood::projected(&inputs, &additive)
        } else {
            Likelihood::Direct(Direct {
                additive,
                multiplicative,
                xa: vec![0.0; n],
                xm: vec![0.0; n],
                gram: None,
            })
        };
        Ok(Self { inputs, likelihood })
    }

    /// The negative log density (up to a constant) at `x`, writing its
    /// gradient into `grad`.
    ///
    /// Returns `None` if either is not finite, which the optimizer treats
    /// like Stan treats a rejected evaluation.
    fn eval(&mut self, x: &[f64], grad: &mut [f64]) -> Option<f64> {
        let inputs = &self.inputs;
        let p = inputs.unpack(x);
        let sigma2 = (2.0 * p.log_sigma).exp();
        grad.fill(0.0);
        let rss = match &mut self.likelihood {
            Likelihood::Projected(projected) => projected.rss(&x[..inputs.n_theta()], sigma2, grad),
            Likelihood::Direct(direct) => direct.rss(inputs, &p, sigma2, grad),
        };
        inputs.objective(&p, sigma2, rss, grad)
    }

    /// Solve for `beta` exactly in [`Model::eval_solving_beta`], if the
    /// model allows it. Returns whether it does.
    ///
    /// With a logistic trend and only additive features, the mean is linear
    /// in `beta` for a given trend, and the objective is quadratic in it. So
    /// rather than leaving `beta` to the optimizer, each evaluation can solve
    /// for the `beta` that minimizes the objective given the other
    /// parameters, which is a `K x K` linear system. That leaves the
    /// optimizer fewer parameters, and takes out the strong coupling between
    /// the trend and the seasonalities, so L-BFGS needs far fewer iterations.
    /// (A linear trend is linear in every parameter, so
    /// [`Likelihood::Projected`] already covers that.)
    fn solve_beta(&mut self) -> bool {
        let Likelihood::Direct(direct) = &mut self.likelihood else {
            return false;
        };
        if self.inputs.trend_indicator != TrendIndicator::Logistic
            || !direct.multiplicative.is_empty()
        {
            return false;
        }
        let kk = self.inputs.n_regressors;
        let mut gram = vec![0.0; kk * kk];
        for (a, (j, col_j)) in direct.additive.iter().enumerate() {
            for (k, col_k) in &direct.additive[a..] {
                let g = dot_lanes(col_j, col_k);
                gram[j * kk + k] = g;
                gram[k * kk + j] = g;
            }
        }
        direct.gram = Some(gram);
        true
    }

    /// Like [`Model::eval`], but first sets `beta` in `x` to its optimum given
    /// the other parameters: see [`Model::solve_beta`], which must have
    /// returned `true`.
    ///
    /// The gradient with respect to the other parameters is then that of
    /// the objective with `beta` at its optimum: since the objective's
    /// gradient with respect to `beta` is zero there, the gradient with
    /// `beta` held fixed is the same. The gradient with respect to `beta`
    /// is not computed.
    ///
    /// Returns `None` if the objective is not finite, or if solving for
    /// `beta` fails because the system is singular in floating point.
    fn eval_solving_beta(&mut self, x: &mut [f64], grad: &mut [f64]) -> Option<f64> {
        let Self { inputs, likelihood } = self;
        let Likelihood::Direct(direct) = likelihood else {
            unreachable!("solve_beta only allows a direct likelihood");
        };
        let sigma2 = (2.0 * x[inputs.n_params() - 1]).exp();
        grad.fill(0.0);
        let rss = direct.rss_solving_beta(inputs, x, sigma2, grad)?;
        inputs.objective(&inputs.unpack(x), sigma2, rss, grad)
    }
}

impl Inputs<'_> {
    /// The objective at `p`, given the residual sum of squares, adding the
    /// gradient of the priors and of the likelihood's dependence on `sigma_obs`
    /// to `grad`.
    fn objective(&self, p: &Params<'_>, sigma2: f64, rss: f64, grad: &mut [f64]) -> Option<f64> {
        let inputs = self;

        // Priors:
        //   k ~ normal(0, 5); m ~ normal(0, 5); delta ~ double_exponential(0, tau);
        //   sigma_obs ~ normal(0, 0.5); beta ~ normal(0, sigmas).
        let mut f = (p.k * p.k + p.m * p.m) / 50.0 + 2.0 * sigma2;
        grad[K] += p.k / 25.0;
        grad[M] += p.m / 25.0;
        let (grad_delta, grad_rest) = grad[DELTA..].split_at_mut(inputs.n_changepoints);
        for (g, &d) in grad_delta.iter_mut().zip(p.delta) {
            f += d.abs() * inputs.inv_tau;
            // Stan's derivative of |x| is 0 at 0.
            *g += sign(d) * inputs.inv_tau;
        }
        let (grad_beta, grad_log_sigma) = grad_rest.split_at_mut(inputs.n_regressors);
        for ((g, &b), &prec) in grad_beta.iter_mut().zip(p.beta).zip(&inputs.beta_precision) {
            f += 0.5 * b * b * prec;
            *g += b * prec;
        }
        // Likelihood, and the Jacobian of sigma_obs = exp(log_sigma) if requested.
        let n = inputs.y.len() as f64;
        let jacobian = if inputs.jacobian { 1.0 } else { 0.0 };
        f += n * p.log_sigma + rss / (2.0 * sigma2) - jacobian * p.log_sigma;
        grad_log_sigma[0] = n + 4.0 * sigma2 - rss / sigma2 - jacobian;

        (f.is_finite() && grad.iter().all(|g| g.is_finite())).then_some(f)
    }
}

/// Precomputed data for the projected likelihood: see [`Likelihood::Projected`].
#[derive(Debug)]
struct Projected {
    /// `R`, row-major with shape `(rows, P)`; upper triangular.
    r: Vec<f64>,
    rows: usize,
    z: Vec<f64>,
    c0: f64,
    /// Scratch space for `z - R * theta`.
    resid: Vec<f64>,
}

impl Likelihood {
    /// Set up the projected likelihood: see [`Likelihood::Projected`].
    fn projected(inputs: &Inputs<'_>, additive: &[(usize, Vec<f64>)]) -> Self {
        let n = inputs.y.len();
        let p = inputs.n_theta();
        // The design matrix, column-major. Columns for parameters which
        // don't affect the mean are left as zeros.
        let mut d = vec![0.0; n * p];
        if inputs.trend_indicator == TrendIndicator::Linear {
            d[K * n..(K + 1) * n].copy_from_slice(inputs.t);
            for (j, &t_change) in inputs.t_change.iter().enumerate() {
                let col = &mut d[(DELTA + j) * n..(DELTA + j + 1) * n];
                // Points in segments after changepoint `j`.
                let start = inputs.segment_start[j + 1];
                for (d, t) in col[start..].iter_mut().zip(&inputs.t[start..]) {
                    *d = t - t_change;
                }
            }
        }
        d[M * n..(M + 1) * n].fill(1.0);
        for (k, col) in additive {
            let j = DELTA + inputs.n_changepoints + k;
            d[j * n..(j + 1) * n].copy_from_slice(col);
        }

        // Householder QR, applying the reflections to `y` as we go.
        let rows = n.min(p);
        let mut y = inputs.y.to_vec();
        let mut r = vec![0.0; rows * p];
        for j in 0..rows {
            let (left, right) = d.split_at_mut((j + 1) * n);
            let v = &mut left[j * n + j..];
            let norm = dot_lanes(v, v).sqrt();
            if norm == 0.0 {
                // Nothing to eliminate: leave R[j, j] as zero.
                for l in j + 1..p {
                    r[j * p + l] = right[(l - j - 1) * n + j];
                }
                continue;
            }
            let alpha = if v[0] > 0.0 { -norm } else { norm };
            // v = x - alpha * e1, so H = I - 2 v v' / v'v maps x to alpha * e1.
            let vtv = 2.0 * (norm * norm - alpha * v[0]);
            v[0] -= alpha;
            let v = &*v;
            let reflect = |x: &mut [f64]| {
                let s = 2.0 * dot_lanes(v, x) / vtv;
                axpy(-s, v, x);
            };
            for l in j + 1..p {
                let col = &mut right[(l - j - 1) * n + j..(l - j) * n];
                reflect(col);
                r[j * p + l] = col[0];
            }
            reflect(&mut y[j..]);
            r[j * p + j] = alpha;
        }
        let c0 = dot_lanes(&y[rows..], &y[rows..]);
        y.truncate(rows);
        Self::Projected(Projected {
            r,
            rows,
            z: y,
            c0,
            resid: vec![0.0; rows],
        })
    }
}

impl Projected {
    /// The residual sum of squares at `theta`, adding
    /// d(rss / (2 sigma^2))/d(theta) to `grad`.
    fn rss(&mut self, theta: &[f64], sigma2: f64, grad: &mut [f64]) -> f64 {
        let p = theta.len();
        for (i, (resid, z)) in self.resid.iter_mut().zip(&self.z).enumerate() {
            *resid = z - dot_lanes(&self.r[i * p + i..(i + 1) * p], &theta[i..]);
        }
        for (i, resid) in self.resid.iter().enumerate().take(self.rows) {
            axpy(
                -resid / sigma2,
                &self.r[i * p + i..(i + 1) * p],
                &mut grad[i..p],
            );
        }
        self.c0 + dot_lanes(&self.resid, &self.resid)
    }
}

impl Inputs<'_> {
    /// The number of parameters other than `log(sigma_obs)`.
    fn n_theta(&self) -> usize {
        DELTA + self.n_changepoints + self.n_regressors
    }

    fn n_params(&self) -> usize {
        self.n_theta() + 1
    }

    fn unpack<'x>(&self, x: &'x [f64]) -> Params<'x> {
        let (delta, rest) = x[DELTA..].split_at(self.n_changepoints);
        let (beta, log_sigma) = rest.split_at(self.n_regressors);
        Params {
            k: x[K],
            m: x[M],
            delta,
            beta,
            log_sigma: log_sigma[0],
        }
    }

    fn segments(&self, p: &Params<'_>) -> Segments {
        let mut rate = Vec::with_capacity(self.n_changepoints + 1);
        let mut offset = Vec::with_capacity(self.n_changepoints + 1);
        rate.push(p.k);
        offset.push(p.m);
        for (j, (&delta, &t_change)) in p.delta.iter().zip(self.t_change).enumerate() {
            let next_rate = rate[j] + delta;
            let next_offset = match self.trend_indicator {
                // Mirrors `logistic_gamma` in the Stan model, which adjusts the
                // offsets to keep the trend continuous.
                TrendIndicator::Logistic => {
                    offset[j] + (t_change - offset[j]) * (1.0 - rate[j] / next_rate)
                }
                TrendIndicator::Linear => offset[j] - t_change * delta,
                TrendIndicator::Flat => offset[j],
            };
            rate.push(next_rate);
            offset.push(next_offset);
        }
        Segments { rate, offset }
    }

    /// The points in segment `c`.
    fn segment(&self, c: usize) -> std::ops::Range<usize> {
        self.segment_start[c]..self.segment_start[c + 1]
    }

    fn trend(&self, p: &Params<'_>) -> Vec<f64> {
        let seg = self.segments(p);
        let mut trend = Vec::with_capacity(self.y.len());
        for c in 0..=self.n_changepoints {
            let (rate, offset) = (seg.rate[c], seg.offset[c]);
            let range = self.segment(c);
            let t = &self.t[range.clone()];
            match self.trend_indicator {
                TrendIndicator::Linear => trend.extend(t.iter().map(|t| rate * t + offset)),
                TrendIndicator::Logistic => trend.extend(
                    t.iter()
                        .zip(&self.cap[range])
                        .map(|(t, cap)| cap * inv_logit(rate * (t - offset))),
                ),
                TrendIndicator::Flat => trend.extend(t.iter().map(|_| offset)),
            }
        }
        trend
    }
}

impl Direct {
    /// Compute the residual sum of squares directly, adding
    /// d(rss / (2 sigma^2))/d(theta) to `grad`.
    fn rss(&mut self, inputs: &Inputs<'_>, p: &Params<'_>, sigma2: f64, grad: &mut [f64]) -> f64 {
        let t = inputs.t;
        let (trend_indicator, n_changepoints) = (inputs.trend_indicator, inputs.n_changepoints);
        let Self {
            additive,
            multiplicative,
            xa,
            xm,
            ..
        } = self;
        xa.fill(0.0);
        for (k, col) in additive.iter() {
            axpy(p.beta[*k], col, xa);
        }
        xm.fill(0.0);
        for (k, col) in multiplicative.iter() {
            axpy(p.beta[*k], col, xm);
        }

        // y ~ normal(trend .* (1 + X_sm * beta) + X_sa * beta, sigma_obs).
        // For each point compute the residual, then overwrite `xa` and `xm`
        // with the derivatives of rss / (2 sigma^2) with respect to them.
        // Also sum the derivatives with respect to each segment's linear
        // predictor (and that times t), to back-propagate to the trend
        // parameters below.
        let seg = inputs.segments(p);
        let mut seg_grad = vec![0.0; n_changepoints + 1];
        let mut seg_grad_t = vec![0.0; n_changepoints + 1];
        let mut rss = 0.0;
        let inv_sigma2 = 1.0 / sigma2;
        for c in 0..=n_changepoints {
            let range = inputs.segment(c);
            let (rate, offset) = (seg.rate[c], seg.offset[c]);
            let (y, t, cap) = (
                &inputs.y[range.clone()],
                &t[range.clone()],
                &inputs.cap[range.clone()],
            );
            let (xa, xm) = (&mut xa[range.clone()], &mut xm[range]);
            let (mut sg, mut sgt) = (0.0, 0.0);
            for i in 0..y.len() {
                let (trend, dtrend) = match trend_indicator {
                    TrendIndicator::Linear => (rate * t[i] + offset, 1.0),
                    TrendIndicator::Logistic => {
                        let s = inv_logit(rate * (t[i] - offset));
                        (cap[i] * s, cap[i] * s * (1.0 - s))
                    }
                    TrendIndicator::Flat => (offset, 1.0),
                };
                let mult = 1.0 + xm[i];
                let resid = y[i] - (trend * mult + xa[i]);
                rss += resid * resid;
                let w = -resid * inv_sigma2;
                xa[i] = w;
                xm[i] = w * trend;
                let d = w * mult * dtrend;
                sg += d;
                sgt += d * t[i];
            }
            seg_grad[c] = sg;
            seg_grad_t[c] = sgt;
        }

        let grad_beta = &mut grad[DELTA + n_changepoints..];
        for (k, col) in additive.iter() {
            grad_beta[*k] += dot_lanes(col, xa);
        }
        for (k, col) in multiplicative.iter() {
            grad_beta[*k] += dot_lanes(col, xm);
        }
        inputs.backprop_segments(&seg, &seg_grad, &seg_grad_t, grad);
        rss
    }

    /// Set `beta` in `x` to its optimum given the other parameters, then
    /// compute the residual sum of squares, adding d(rss / (2 sigma^2)) with
    /// respect to the trend's parameters to `grad`. See
    /// [`Model::eval_solving_beta`].
    fn rss_solving_beta(
        &mut self,
        inputs: &Inputs<'_>,
        x: &mut [f64],
        sigma2: f64,
        grad: &mut [f64],
    ) -> Option<f64> {
        let Self {
            additive,
            xa,
            xm,
            gram,
            ..
        } = self;
        let gram = gram.as_ref().expect("solve_beta was called");
        let (n_changepoints, kk) = (inputs.n_changepoints, inputs.n_regressors);
        let seg = inputs.segments(&inputs.unpack(x));

        // The residuals with `beta = 0` in `xa`, and the derivative of the
        // trend with respect to its segment's linear predictor in `xm`.
        for c in 0..=n_changepoints {
            let range = inputs.segment(c);
            let (rate, offset) = (seg.rate[c], seg.offset[c]);
            let (y, t, cap) = (
                &inputs.y[range.clone()],
                &inputs.t[range.clone()],
                &inputs.cap[range.clone()],
            );
            let (xa, xm) = (&mut xa[range.clone()], &mut xm[range]);
            for i in 0..y.len() {
                let s = inv_logit(rate * (t[i] - offset));
                xa[i] = y[i] - cap[i] * s;
                xm[i] = cap[i] * s * (1.0 - s);
            }
        }

        // Minimize |resid - X_sa * beta|^2 / (2 sigma^2) + beta' P beta / 2,
        // where P is the diagonal of the priors' precisions:
        // (X_sa' X_sa + sigma^2 P) beta = X_sa' resid.
        let beta = &mut x[DELTA + n_changepoints..DELTA + n_changepoints + kk];
        beta.fill(0.0);
        for (k, col) in additive.iter() {
            beta[*k] = dot_lanes(col, xa);
        }
        let mut a = gram.clone();
        for (k, prec) in inputs.beta_precision.iter().enumerate() {
            a[k * kk + k] += sigma2 * prec;
        }
        if !cholesky_solve(&mut a, beta) {
            return None;
        }
        for (k, col) in additive.iter() {
            axpy(-beta[*k], col, xa);
        }

        let mut seg_grad = vec![0.0; n_changepoints + 1];
        let mut seg_grad_t = vec![0.0; n_changepoints + 1];
        let mut rss = 0.0;
        let inv_sigma2 = 1.0 / sigma2;
        for c in 0..=n_changepoints {
            let range = inputs.segment(c);
            let t = &inputs.t[range.clone()];
            let (resid, dtrend) = (&xa[range.clone()], &xm[range]);
            let (mut sg, mut sgt) = (0.0, 0.0);
            for i in 0..t.len() {
                rss += resid[i] * resid[i];
                let d = -resid[i] * inv_sigma2 * dtrend[i];
                sg += d;
                sgt += d * t[i];
            }
            seg_grad[c] = sg;
            seg_grad_t[c] = sgt;
        }
        inputs.backprop_segments(&seg, &seg_grad, &seg_grad_t, grad);
        Some(rss)
    }
}

impl Inputs<'_> {
    /// Given the derivatives of the objective with respect to each segment's
    /// linear predictor (`seg_grad`) and that times `t` (`seg_grad_t`), add
    /// its derivatives with respect to `k`, `m` and `delta` to `grad`.
    fn backprop_segments(
        &self,
        seg: &Segments,
        seg_grad: &[f64],
        seg_grad_t: &[f64],
        grad: &mut [f64],
    ) {
        let (trend_indicator, n_changepoints, t_change) =
            (self.trend_indicator, self.n_changepoints, self.t_change);
        let (grad_k, rest) = grad
            .split_first_mut()
            .expect("grad has at least 3 elements");
        let (grad_m, rest) = rest
            .split_first_mut()
            .expect("grad has at least 3 elements");
        let grad_delta = &mut rest[..n_changepoints];
        match trend_indicator {
            TrendIndicator::Flat => *grad_m += seg_grad.iter().sum::<f64>(),
            TrendIndicator::Linear => {
                let (mut rate_adj, mut offset_adj) = (0.0, 0.0);
                for c in (0..=n_changepoints).rev() {
                    rate_adj += seg_grad_t[c];
                    offset_adj += seg_grad[c];
                    if c > 0 {
                        grad_delta[c - 1] += rate_adj - t_change[c - 1] * offset_adj;
                    }
                }
                *grad_k += rate_adj;
                *grad_m += offset_adj;
            }
            TrendIndicator::Logistic => {
                // Adjoints of each segment's rate and offset.
                let mut rate_adj: Vec<f64> = (0..=n_changepoints)
                    .map(|c| seg_grad_t[c] - seg.offset[c] * seg_grad[c])
                    .collect();
                let mut offset_adj: Vec<f64> = (0..=n_changepoints)
                    .map(|c| -seg.rate[c] * seg_grad[c])
                    .collect();
                for j in (0..n_changepoints).rev() {
                    // offset[j + 1] = offset[j] + gamma, where
                    // gamma = (t_change[j] - offset[j]) * (1 - rate[j] / rate[j + 1]).
                    let gamma_adj = offset_adj[j + 1];
                    let dist = t_change[j] - seg.offset[j];
                    let (r0, r1) = (seg.rate[j], seg.rate[j + 1]);
                    offset_adj[j] += gamma_adj * (r0 / r1);
                    rate_adj[j] -= gamma_adj * dist / r1;
                    rate_adj[j + 1] += gamma_adj * dist * r0 / (r1 * r1);
                    // rate[j + 1] = rate[j] + delta[j].
                    grad_delta[j] += rate_adj[j + 1];
                    rate_adj[j] += rate_adj[j + 1];
                }
                *grad_k += rate_adj[0];
                *grad_m += offset_adj[0];
            }
        }
    }
}

/// A dot product, with independent accumulators so that it vectorizes.
#[inline]
fn dot_lanes(a: &[f64], b: &[f64]) -> f64 {
    const LANES: usize = 8;
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut acc = [0.0; LANES];
    let ((a_chunks, a_rest), (b_chunks, b_rest)) = (a.as_chunks::<LANES>(), b.as_chunks::<LANES>());
    for (a, b) in a_chunks.iter().zip(b_chunks) {
        for l in 0..LANES {
            acc[l] += a[l] * b[l];
        }
    }
    // This order lets the compiler keep adjacent lanes together in 2- or
    // 4-lane vectors, and gives the same result whichever it uses.
    let mut sum = ((acc[0] + acc[4]) + (acc[2] + acc[6])) + ((acc[1] + acc[5]) + (acc[3] + acc[7]));
    for (a, b) in a_rest.iter().zip(b_rest) {
        sum += a * b;
    }
    sum
}

/// Solve `a * x = b` for symmetric positive definite `a`, row-major and
/// `n x n` where `n = b.len()`, by Cholesky decomposition, overwriting `b`
/// with `x` and `a` with the decomposition. Returns `false`, leaving `b`
/// unsolved, if `a` is not positive definite in floating point.
fn cholesky_solve(a: &mut [f64], b: &mut [f64]) -> bool {
    let n = b.len();
    // a = L L', with L in the lower triangle.
    for j in 0..n {
        let d = (a[j * n + j] - dot(&a[j * n..j * n + j], &a[j * n..j * n + j])).sqrt();
        if d.is_nan() || d <= 0.0 {
            return false;
        }
        a[j * n + j] = d;
        for i in j + 1..n {
            let v = a[i * n + j] - dot(&a[i * n..i * n + j], &a[j * n..j * n + j]);
            a[i * n + j] = v / d;
        }
    }
    // L y = b, then L' x = y.
    for i in 0..n {
        b[i] = (b[i] - dot(&a[i * n..i * n + i], &b[..i])) / a[i * n + i];
    }
    for i in (0..n).rev() {
        let v: f64 = (i + 1..n).map(|l| a[l * n + i] * b[l]).sum();
        b[i] = (b[i] - v) / a[i * n + i];
    }
    true
}

/// `y += alpha * x`.
#[inline]
fn axpy(alpha: f64, x: &[f64], y: &mut [f64]) {
    for (y, x) in y.iter_mut().zip(x) {
        *y += alpha * x;
    }
}

/// Stan's `inv_logit`.
fn inv_logit(x: f64) -> f64 {
    if x < 0.0 {
        let e = x.exp();
        e / (1.0 + e)
    } else {
        1.0 / (1.0 + (-x).exp())
    }
}

/// Stan's `sign`, which is 0 at 0.
fn sign(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

// ---------------------------------------------------------------------------
// L-BFGS, ported from Stan's `stan/optimization/bfgs.hpp`,
// `bfgs_linesearch.hpp` and `lbfgs_update.hpp`.
// ---------------------------------------------------------------------------

// Stan's line search settings (`LSOptions`).
const C1: f64 = 1e-4;
const C2: f64 = 0.9;
const MIN_ALPHA: f64 = 1e-12;
const MAX_LS_ITERS: usize = 20;
const MAX_LS_RESTARTS: usize = 10;
const MIN_ZOOM_RANGE: f64 = 1e-16;

/// Convergence settings, with the defaults used by CmdStan and the
/// Stan-based optimizers in this crate.
struct Settings {
    history_size: usize,
    init_alpha: f64,
    tol_obj: f64,
    tol_rel_obj: f64,
    tol_grad: f64,
    tol_rel_grad: f64,
    tol_param: f64,
    max_iter: usize,
}

impl Settings {
    fn new(opts: &OptimizeOpts) -> Self {
        Self {
            history_size: opts.history_size.unwrap_or(5) as usize,
            init_alpha: opts.init_alpha.unwrap_or(1e-3),
            tol_obj: opts.tol_obj.unwrap_or(1e-12),
            tol_rel_obj: opts.tol_rel_obj.unwrap_or(1e4),
            tol_grad: opts.tol_grad.unwrap_or(1e-8),
            tol_rel_grad: opts.tol_rel_grad.unwrap_or(1e7),
            tol_param: opts.tol_param.unwrap_or(1e-8),
            max_iter: opts.iter.unwrap_or(2000) as usize,
        }
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

/// A point at which the objective has been evaluated.
struct Point {
    x: Vec<f64>,
    f: f64,
    g: Vec<f64>,
}

impl Point {
    /// Evaluate the objective at `x0 + alpha * p`, returning `false` if that fails.
    fn eval_at<F>(&mut self, func: &mut F, x0: &[f64], alpha: f64, p: &[f64]) -> bool
    where
        F: FnMut(&[f64], &mut [f64]) -> Option<f64>,
    {
        for ((x, x0), p) in self.x.iter_mut().zip(x0).zip(p) {
            *x = x0 + alpha * p;
        }
        match func(&self.x, &mut self.g) {
            Some(f) => {
                self.f = f;
                true
            }
            None => false,
        }
    }
}

/// The limited-memory BFGS approximation to the inverse Hessian (`LBFGSUpdate`).
struct History {
    capacity: usize,
    /// `(1 / (y . s), y, s)` for the most recent steps, oldest first.
    updates: VecDeque<(f64, Vec<f64>, Vec<f64>)>,
    gamma: f64,
}

impl History {
    /// Add a step, returning the factor to rescale the step size by if `reset`.
    fn update(&mut self, y: Vec<f64>, s: Vec<f64>, reset: bool) -> f64 {
        let sy = dot(&y, &s);
        let yy = dot(&y, &y);
        let b0 = if reset {
            self.updates.clear();
            yy / sy
        } else {
            1.0
        };
        self.gamma = sy / yy;
        if self.capacity > 0 {
            if self.updates.len() == self.capacity {
                self.updates.pop_front();
            }
            self.updates.push_back((1.0 / sy, y, s));
        }
        b0
    }

    /// Two-loop recursion to compute the search direction from gradient `g`.
    fn search_direction(&self, p: &mut [f64], g: &[f64]) {
        for (p, g) in p.iter_mut().zip(g) {
            *p = -g;
        }
        let mut alphas = vec![0.0; self.updates.len()];
        for ((rho, y, s), alpha) in self.updates.iter().zip(&mut alphas).rev() {
            *alpha = rho * dot(s, p);
            p.iter_mut().zip(y).for_each(|(p, y)| *p -= *alpha * y);
        }
        p.iter_mut().for_each(|p| *p *= self.gamma);
        for ((rho, y, s), alpha) in self.updates.iter().zip(&alphas) {
            let beta = rho * dot(y, p);
            p.iter_mut()
                .zip(s)
                .for_each(|(p, s)| *p += (alpha - beta) * s);
        }
    }
}

/// Stan's `CubicInterp`: the minimizer in `[lo, hi]` of the cubic through
/// `(0, 0)` and `(x1, f1)` with slopes `df0` and `df1`.
fn cubic_interp(df0: f64, x1: f64, f1: f64, df1: f64, lo: f64, hi: f64) -> f64 {
    let c3 = (-12.0 * f1 + 6.0 * x1 * (df0 + df1)) / (x1 * x1 * x1);
    let c2 = -(4.0 * df0 + 2.0 * df1) / x1 + 6.0 * f1 / (x1 * x1);
    let c1 = df0;
    let cubic = |x: f64| x * (x * (x * c3 / 3.0 + c2) / 2.0 + c1);
    let t_s = (c2 * c2 - 2.0 * c1 * c3).sqrt();
    let s1 = -(c2 + t_s) / c3;
    let s2 = -(c2 - t_s) / c3;

    let (mut min_x, mut min_f) = (lo, cubic(lo));
    if cubic(hi) < min_f {
        (min_x, min_f) = (hi, cubic(hi));
    }
    for s in [s1, s2] {
        if lo < s && s < hi && cubic(s) < min_f {
            (min_x, min_f) = (s, cubic(s));
        }
    }
    min_x
}

/// The fixed parts of a line search from `x` along `p`.
struct LineSearch<'a> {
    x: &'a [f64],
    f: f64,
    p: &'a [f64],
    c1dfp: f64,
    c2dfp: f64,
}

impl LineSearch<'_> {
    /// Stan's `WolfLSZoom`. `lo` and `hi` are `(alpha, f, df/dalpha)`.
    fn zoom<F>(
        &self,
        func: &mut F,
        alpha: &mut f64,
        out: &mut Point,
        lo: (f64, f64, f64),
        hi: (f64, f64, f64),
    ) -> bool
    where
        F: FnMut(&[f64], &mut [f64]) -> Option<f64>,
    {
        let ((mut alo, mut alo_f, mut alo_dfp), (mut ahi, mut ahi_f, mut ahi_dfp)) = (lo, hi);
        let mut iter = 0;
        loop {
            iter += 1;
            if (alo - ahi).abs() < MIN_ZOOM_RANGE {
                return false;
            }
            let (lower, upper) = (alo.min(ahi), alo.max(ahi));
            if iter % 5 == 0 {
                *alpha = 0.5 * (alo + ahi);
            } else {
                let d1 = alo_dfp + ahi_dfp - 3.0 * (alo_f - ahi_f) / (alo - ahi);
                let mut d2 = (d1 * d1 - alo_dfp * ahi_dfp).sqrt();
                if ahi < alo {
                    d2 = -d2;
                }
                *alpha = ahi - (ahi - alo) * (ahi_dfp + d2 - d1) / (ahi_dfp - alo_dfp + 2.0 * d2);
                let margin = 0.01 * (alo - ahi).abs();
                if !alpha.is_finite() || *alpha < lower + margin || *alpha > upper - margin {
                    *alpha = 0.5 * (alo + ahi);
                }
            }
            while !out.eval_at(func, self.x, *alpha, self.p) {
                *alpha = 0.5 * (*alpha + lower);
                if (lower - *alpha).abs() < MIN_ZOOM_RANGE {
                    return false;
                }
            }
            let new_dfp = dot(&out.g, self.p);
            if out.f > self.f + *alpha * self.c1dfp || out.f >= alo_f {
                (ahi, ahi_f, ahi_dfp) = (*alpha, out.f, new_dfp);
            } else {
                if new_dfp.abs() <= -self.c2dfp {
                    return true;
                }
                if new_dfp * (ahi - alo) >= 0.0 {
                    (ahi, ahi_f, ahi_dfp) = (alo, alo_f, alo_dfp);
                }
                (alo, alo_f, alo_dfp) = (*alpha, out.f, new_dfp);
            }
        }
    }
}

/// Stan's `WolfeLineSearch`: search from `start` along `p` for a point
/// satisfying the strong Wolfe conditions, starting with step size `alpha`.
///
/// On success, `out` holds the new point and `alpha` the step size taken.
fn wolfe_line_search<F>(
    func: &mut F,
    alpha: &mut f64,
    out: &mut Point,
    p: &[f64],
    start: &Point,
) -> bool
where
    F: FnMut(&[f64], &mut [f64]) -> Option<f64>,
{
    let dfp = dot(&start.g, p);
    let ls = LineSearch {
        x: &start.x,
        f: start.f,
        p,
        c1dfp: C1 * dfp,
        c2dfp: C2 * dfp,
    };
    let (mut alpha0, mut alpha1) = (MIN_ALPHA, *alpha);
    let (mut prev_f, mut prev_dfp) = (start.f, dfp);
    let (mut iters, mut restarts) = (0, 0);
    loop {
        if iters >= MAX_LS_ITERS {
            return false;
        }
        if !out.eval_at(func, &start.x, alpha1, p) {
            if restarts >= MAX_LS_RESTARTS {
                return false;
            }
            alpha1 = 0.5 * (alpha0 + alpha1);
            restarts += 1;
            continue;
        }
        restarts = 0;
        let new_dfp = dot(&out.g, p);
        let new = (alpha1, out.f, new_dfp);
        let prev = (alpha0, prev_f, prev_dfp);
        // Stan checks sufficient decrease using the initial step size here.
        if out.f > start.f + *alpha * ls.c1dfp || (out.f >= prev_f && iters > 0) {
            return ls.zoom(func, alpha, out, prev, new);
        }
        if new_dfp.abs() <= -ls.c2dfp {
            *alpha = alpha1;
            return true;
        }
        if new_dfp >= 0.0 {
            return ls.zoom(func, alpha, out, new, prev);
        }
        (alpha0, prev_f, prev_dfp) = new;
        alpha1 *= 10.0;
        iters += 1;
    }
}

/// Minimize `func` from `x0` using Stan's L-BFGS (`BFGSMinimizer` with `LBFGSUpdate`).
///
/// `func` evaluates the objective at its first argument and writes the
/// gradient into its second, returning `None` if the evaluation failed.
fn minimize<F>(func: &mut F, x0: Vec<f64>, settings: &Settings) -> Result<Vec<f64>, Error>
where
    F: FnMut(&[f64], &mut [f64]) -> Option<f64>,
{
    let n = x0.len();
    let mut g0 = vec![0.0; n];
    let f0 = func(&x0, &mut g0).ok_or_else(|| {
        Error::static_str("log density or its gradient is not finite at the initial parameters")
    })?;
    let mut curr = Point {
        x: x0,
        f: f0,
        g: g0,
    };
    let mut prev = Point {
        x: vec![0.0; n],
        f: 0.0,
        g: vec![0.0; n],
    };
    let mut p: Vec<f64> = curr.g.iter().map(|g| -g).collect();
    let mut prev_p = vec![0.0; n];
    let mut prev_alpha = 0.0;
    let mut history = History {
        capacity: settings.history_size,
        updates: VecDeque::with_capacity(settings.history_size),
        gamma: 1.0,
    };

    let mut iter = 0;
    loop {
        iter += 1;
        // Whether the Hessian approximation was reset, either because this is
        // the first iteration or because the line search failed.
        let mut reset = iter == 1;
        let mut reset_after_failure = false;
        let mut alpha = loop {
            if reset {
                for (p, g) in p.iter_mut().zip(&curr.g) {
                    *p = -g;
                }
            }
            let mut alpha = if iter > 1 && !reset_after_failure {
                // Guess the step size by cubic interpolation along the previous step.
                (1.01
                    * cubic_interp(
                        dot(&prev.g, &prev_p),
                        prev_alpha,
                        curr.f - prev.f,
                        dot(&curr.g, &prev_p),
                        MIN_ALPHA,
                        1.0,
                    ))
                .min(1.0)
            } else {
                settings.init_alpha
            };
            if wolfe_line_search(func, &mut alpha, &mut prev, &p, &curr) {
                break alpha;
            }
            if reset {
                return Err(Error::static_str(
                    "line search failed to achieve a sufficient decrease, no more progress can be made",
                ));
            }
            reset = true;
            reset_after_failure = true;
        };

        // The new point is now in `prev`: make it current.
        std::mem::swap(&mut curr, &mut prev);
        std::mem::swap(&mut p, &mut prev_p);
        let s: Vec<f64> = curr.x.iter().zip(&prev.x).map(|(a, b)| a - b).collect();
        let y: Vec<f64> = curr.g.iter().zip(&prev.g).map(|(a, b)| a - b).collect();
        let grad_norm = norm(&curr.g);
        let step_norm = norm(&s);
        if reset {
            let b0 = history.update(y, s, true);
            prev_p.iter_mut().for_each(|p| *p /= b0);
            alpha *= b0;
        } else {
            history.update(y, s, false);
        }
        prev_alpha = alpha;
        history.search_direction(&mut p, &curr.g);

        let rel_obj_decrease = (prev.f - curr.f).abs() / prev.f.abs().max(curr.f.abs()).max(1.0);
        let rel_grad_norm = -dot(&p, &curr.g) / curr.f.abs().max(1.0);
        let converged = if (prev.f - curr.f).abs() < settings.tol_obj {
            "absolute change in objective function was below tolerance"
        } else if grad_norm < settings.tol_grad {
            "gradient norm is below tolerance"
        } else if step_norm < settings.tol_param {
            "absolute parameter change was below tolerance"
        } else if iter >= settings.max_iter {
            tracing::warn!(
                iterations = iter,
                "maximum number of iterations hit, may not be at an optimum"
            );
            return Ok(curr.x);
        } else if rel_obj_decrease < settings.tol_rel_obj * f64::EPSILON {
            "relative change in objective function was below tolerance"
        } else if rel_grad_norm < settings.tol_rel_grad * f64::EPSILON {
            "relative gradient magnitude is below tolerance"
        } else {
            continue;
        };
        tracing::debug!(
            iterations = iter,
            log_prob = -curr.f,
            "convergence detected: {converged}"
        );
        return Ok(curr.x);
    }
}

// ---------------------------------------------------------------------------
// Newton's method, ported from Stan's `stan/services/optimize/newton.hpp`,
// `stan/optimization/newton.hpp` and `stan/model/grad_hess_log_prob.hpp`.
// ---------------------------------------------------------------------------

/// Minimize `func` from `x0` using Stan's Newton optimizer, taking at most
/// `max_iter` steps.
///
/// Like Stan, this stops when an iteration improves the objective by at most
/// `1e-8` (or not at all), and doesn't treat that as an error.
fn newton<F>(func: &mut F, mut x: Vec<f64>, max_iter: usize) -> Result<Vec<f64>, Error>
where
    F: FnMut(&[f64], &mut [f64]) -> Option<f64>,
{
    let n = x.len();
    let mut g = vec![0.0; n];
    let mut f = func(&x, &mut g).ok_or_else(|| {
        Error::static_str("log density or its gradient is not finite at the initial parameters")
    })?;
    let mut hessian = vec![0.0; n * n];
    let mut g_perturbed = vec![0.0; n];
    let mut x_new = vec![0.0; n];
    for iter in 0..max_iter {
        // `grad_hess_log_prob`: the Hessian from finite differences of the gradient.
        // Stan multiplies the finite difference coefficients by `epsilon / 2` where
        // it should divide by `epsilon` (and halve to symmetrize), so its Hessian
        // is scaled down by `epsilon^2`. That only rescales the Newton step, which
        // the line search below then shrinks back, but we keep it to take the
        // same steps.
        const EPSILON: f64 = 1e-3;
        const PERTURBATIONS: [f64; 4] = [-2.0 * EPSILON, -EPSILON, EPSILON, 2.0 * EPSILON];
        const COEFFICIENTS: [f64; 4] = [1.0 / 12.0, -2.0 / 3.0, 2.0 / 3.0, -1.0 / 12.0];
        hessian.fill(0.0);
        x_new.copy_from_slice(&x);
        for d in 0..n {
            for (perturbation, coefficient) in PERTURBATIONS.iter().zip(COEFFICIENTS) {
                x_new[d] = x[d] + perturbation;
                func(&x_new, &mut g_perturbed).ok_or_else(|| {
                    Error::static_str("log density is not finite while estimating the Hessian")
                })?;
                let weight = 0.5 * EPSILON * coefficient;
                for (dd, g) in g_perturbed.iter().enumerate() {
                    hessian[d * n + dd] += weight * g;
                    hessian[dd * n + d] += weight * g;
                }
            }
            x_new[d] = x[d];
        }

        // `make_negative_definite_and_solve`: the Newton direction, using the
        // absolute values of the Hessian's eigenvalues so it always descends.
        let eigen =
            nalgebra::SymmetricEigen::new(nalgebra::DMatrix::from_row_slice(n, n, &hessian));
        let projections = eigen
            .eigenvectors
            .tr_mul(&nalgebra::DVector::from_column_slice(&g));
        let projections = projections.zip_map(&eigen.eigenvalues, |p, l| p / l.abs());
        let direction = &eigen.eigenvectors * projections;

        // `newton_step`: halve the step until it doesn't make the objective worse.
        let f_prev = f;
        let mut step_size = 1.0;
        loop {
            if step_size < 1e-50 {
                // No step helped, so this iteration doesn't move.
                break;
            }
            for ((x_new, x), d) in x_new.iter_mut().zip(&x).zip(direction.iter()) {
                *x_new = x - step_size * d;
            }
            match func(&x_new, &mut g_perturbed) {
                Some(f_new) if f_new <= f => {
                    std::mem::swap(&mut x, &mut x_new);
                    f = f_new;
                    g.copy_from_slice(&g_perturbed);
                    break;
                }
                _ => step_size *= 0.5,
            }
        }
        // Stan's first comparison is with the log density including constants,
        // which never matches, so it always takes at least two iterations.
        if iter > 0 && (f - f_prev).abs() <= 1e-8 {
            tracing::debug!(iterations = iter + 1, log_prob = -f, "Newton converged");
            break;
        }
    }
    Ok(x)
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::positive_float::PositiveFloat;

    /// Deterministic pseudo-random numbers in `[-1, 1)`.
    fn noise(n: usize, seed: u64) -> Vec<f64> {
        let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (0..n)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (state >> 11) as f64 / (1u64 << 52) as f64 - 1.0
            })
            .collect()
    }

    fn pf(x: f64) -> PositiveFloat {
        x.try_into().unwrap()
    }

    /// Test data, with multiplicative features only if `multiplicative`.
    fn data(trend_indicator: TrendIndicator, multiplicative: bool) -> Data {
        let n = 60;
        let n_regressors = 4;
        let t: Vec<f64> = (0..n).map(|i| i as f64 / (n - 1) as f64).collect();
        let y: Vec<f64> = t
            .iter()
            .zip(noise(n, 1))
            .map(|(t, e)| 0.3 + 0.5 * t + 0.1 * (t * 20.0).sin() + 0.05 * e)
            .collect();
        Data {
            T: n as i32,
            y,
            t,
            cap: vec![1.5; n],
            S: 3,
            t_change: vec![0.2, 0.45, 0.7],
            trend_indicator,
            K: n_regressors as i32,
            s_a: if multiplicative {
                vec![1, 1, 0, 1]
            } else {
                vec![1; 4]
            },
            s_m: if multiplicative {
                vec![0, 0, 1, 1]
            } else {
                vec![0; 4]
            },
            X: noise(n * n_regressors, 2),
            sigmas: vec![pf(10.0), pf(1.0), pf(0.5), pf(3.0)],
            tau: pf(0.05),
        }
    }

    /// `[k, m, delta[0..3], beta[0..4], log(sigma_obs)]`, keeping deltas away
    /// from 0 where `|delta|` has a kink.
    const X: [f64; 10] = [0.8, 0.2, 0.3, -0.2, 0.15, 0.4, -0.3, 0.2, 0.1, -1.5];

    #[test]
    fn gradient_matches_finite_differences() {
        for trend in [
            TrendIndicator::Linear,
            TrendIndicator::Logistic,
            TrendIndicator::Flat,
        ] {
            for multiplicative in [false, true] {
                for jacobian in [false, true] {
                    let data = data(trend, multiplicative);
                    let mut model = Model::new(&data, jacobian).unwrap();
                    let projected = matches!(model.likelihood, Likelihood::Projected(_));
                    assert_eq!(
                        projected,
                        trend != TrendIndicator::Logistic && !multiplicative
                    );
                    let x = X.to_vec();
                    assert_eq!(x.len(), model.inputs.n_params());
                    let mut grad = vec![0.0; x.len()];
                    model.eval(&x, &mut grad).unwrap();
                    let mut scratch = vec![0.0; x.len()];
                    for i in 0..x.len() {
                        let h = 1e-6;
                        let (mut lo, mut hi) = (x.clone(), x.clone());
                        lo[i] -= h;
                        hi[i] += h;
                        let fd = (model.eval(&hi, &mut scratch).unwrap()
                            - model.eval(&lo, &mut scratch).unwrap())
                            / (2.0 * h);
                        assert!(
                            (fd - grad[i]).abs() <= 1e-5 * fd.abs().max(1.0),
                            "{trend:?}, multiplicative={multiplicative}, jacobian={jacobian}, \
                             param {i}: analytic {} vs numeric {fd}",
                            grad[i],
                        );
                    }
                }
            }
        }
    }

    /// Identical columns make `X_sa' X_sa + sigma^2 P` singular in floating
    /// point when the priors' precisions round away: here the second pivot
    /// is exactly 0. The fit should then optimize `beta` itself.
    #[test]
    fn falls_back_when_solving_for_beta_fails() {
        let mut data = data(TrendIndicator::Logistic, false);
        data.K = 2;
        data.s_a = vec![1, 1];
        data.s_m = vec![0, 0];
        data.sigmas = vec![pf(1e10); 2];
        data.X = (0..data.T)
            .flat_map(|i| [f64::from(u8::from(i < 16)); 2])
            .collect();
        let mut model = Model::new(&data, false).unwrap();
        assert!(model.solve_beta());
        let mut x = [0.8, 0.2, 0.3, -0.2, 0.15, 0.0, 0.0, 0.0];
        assert!(model.eval_solving_beta(&mut x, &mut [0.0; 8]).is_none());

        let init = InitialParams {
            k: 0.8,
            m: 0.2,
            delta: vec![0.0; 3],
            beta: vec![0.0; 2],
            sigma_obs: pf(1.0),
        };
        let solved = optimize(&init, &data, &OptimizeOpts::default(), true).unwrap();
        let joint = optimize(&init, &data, &OptimizeOpts::default(), false).unwrap();
        assert_eq!(solved.beta, joint.beta);
    }

    /// With `beta` solved for, the gradient with respect to the other
    /// parameters should be that of the objective with `beta` at its optimum.
    #[test]
    fn solving_beta_gradient_matches_finite_differences() {
        for trend in [
            TrendIndicator::Linear,
            TrendIndicator::Logistic,
            TrendIndicator::Flat,
        ] {
            for multiplicative in [false, true] {
                let data = data(trend, multiplicative);
                let mut model = Model::new(&data, false).unwrap();
                let solves = model.solve_beta();
                assert_eq!(solves, trend == TrendIndicator::Logistic && !multiplicative);
                if !solves {
                    continue;
                }
                let beta = 5..9;
                let mut f = |x: &[f64], grad: &mut [f64]| {
                    let mut x = x.to_vec();
                    model.eval_solving_beta(&mut x, grad).unwrap()
                };
                let mut grad = vec![0.0; X.len()];
                f(&X, &mut grad);
                let mut scratch = vec![0.0; X.len()];
                for i in (0..X.len()).filter(|i| !beta.contains(i)) {
                    let h = 1e-6;
                    let (mut lo, mut hi) = (X.to_vec(), X.to_vec());
                    lo[i] -= h;
                    hi[i] += h;
                    let fd = (f(&hi, &mut scratch) - f(&lo, &mut scratch)) / (2.0 * h);
                    assert!(
                        (fd - grad[i]).abs() <= 1e-5 * fd.abs().max(1.0),
                        "param {i}: analytic {} vs numeric {fd}",
                        grad[i],
                    );
                }

                // The solved `beta` minimizes the objective given the rest.
                let mut x = X.to_vec();
                let solved = model.eval_solving_beta(&mut x, &mut grad).unwrap();
                assert_ne!(x[beta.clone()], X[beta.clone()]);
                let mut full_grad = vec![0.0; X.len()];
                let full = model.eval(&x, &mut full_grad).unwrap();
                assert!(
                    (full - solved).abs() <= 1e-12 * full.abs(),
                    "{full} vs {solved}"
                );
                for i in beta.clone() {
                    assert!(
                        full_grad[i].abs() < 1e-9,
                        "d/d beta[{}] = {}",
                        i - 5,
                        full_grad[i]
                    );
                }
            }
        }
    }

    #[test]
    fn objective_matches_stan_model() {
        // Compute the (negative, unnormalized) log density directly from the
        // Stan model's definition, using the dense changepoint matrix.
        for multiplicative in [false, true] {
            let data = data(TrendIndicator::Linear, multiplicative);
            let mut model = Model::new(&data, false).unwrap();
            let x = X;
            let (k, m, sigma) = (x[0], x[1], f64::exp(x[9]));
            let (delta, beta) = (&x[2..5], &x[5..9]);
            let mut expected = k * k / 50.0 + m * m / 50.0 + 2.0 * sigma * sigma;
            expected += delta.iter().map(|d| d.abs() / 0.05).sum::<f64>();
            expected += beta
                .iter()
                .zip(&data.sigmas)
                .map(|(b, s)| b * b / (2.0 * **s * **s))
                .sum::<f64>();
            for i in 0..data.y.len() {
                let a: Vec<f64> = data
                    .t_change
                    .iter()
                    .map(|&tc| if data.t[i] >= tc { 1.0 } else { 0.0 })
                    .collect();
                let trend = (k + dot(&a, delta)) * data.t[i]
                    + (m + a
                        .iter()
                        .zip(delta)
                        .zip(&data.t_change)
                        .map(|((a, d), tc)| -a * tc * d)
                        .sum::<f64>());
                let row = &data.X[i * 4..(i + 1) * 4];
                let xm: f64 = (0..4).map(|j| row[j] * data.s_m[j] as f64 * beta[j]).sum();
                let xa: f64 = (0..4).map(|j| row[j] * data.s_a[j] as f64 * beta[j]).sum();
                let r = data.y[i] - (trend * (1.0 + xm) + xa);
                expected += sigma.ln() + r * r / (2.0 * sigma * sigma);
            }
            let mut grad = vec![0.0; x.len()];
            let actual = model.eval(&x, &mut grad).unwrap();
            assert!(
                (actual - expected).abs() < 1e-9 * expected.abs(),
                "multiplicative={multiplicative}: {actual} vs {expected}"
            );
        }
    }

    #[test]
    fn minimize_rosenbrock() {
        let mut f = |x: &[f64], g: &mut [f64]| {
            let (a, b) = (1.0 - x[0], x[1] - x[0] * x[0]);
            g[0] = -2.0 * a - 400.0 * x[0] * b;
            g[1] = 200.0 * b;
            Some(a * a + 100.0 * b * b)
        };
        let x = minimize(&mut f, vec![-1.2, 1.0], &Settings::new(&Default::default())).unwrap();
        assert!(
            (x[0] - 1.0).abs() < 1e-4 && (x[1] - 1.0).abs() < 1e-4,
            "{x:?}"
        );
    }

    /// Newton should reach an optimum about as good as L-BFGS's.
    /// (It's sometimes better, as L-BFGS can stop early on these small
    /// problems, and sometimes slightly worse, as Newton can stall with
    /// changepoint deltas close to the kink of their Laplace prior.)
    #[test]
    fn newton_matches_lbfgs() {
        for trend in [
            TrendIndicator::Linear,
            TrendIndicator::Logistic,
            TrendIndicator::Flat,
        ] {
            for multiplicative in [false, true] {
                let data = data(trend, multiplicative);
                let mut model = Model::new(&data, false).unwrap();
                let mut f = |x: &[f64], g: &mut [f64]| model.eval(x, g);
                // Prophet's initial values: zero apart from the trend
                // (where `k = 0` would divide by zero in the logistic trend).
                let mut x0 = vec![0.0; X.len()];
                x0[0] = 0.5;
                let lbfgs = minimize(&mut f, x0.clone(), &Settings::new(&Default::default()));
                let newton = newton(&mut f, x0, 2000).unwrap();
                let mut g = vec![0.0; X.len()];
                let (f_lbfgs, f_newton) = (
                    f(&lbfgs.unwrap(), &mut g).unwrap(),
                    f(&newton, &mut g).unwrap(),
                );
                assert!(
                    f_newton <= f_lbfgs + 1e-4 * f_lbfgs.abs(),
                    "{trend:?}, multiplicative={multiplicative}: \
                     L-BFGS reached {f_lbfgs} but Newton {f_newton}"
                );
            }
        }
    }

    #[test]
    fn rejects_bad_initial_point() {
        let mut f = |_: &[f64], _: &mut [f64]| None;
        assert!(minimize(&mut f, vec![0.0], &Settings::new(&Default::default())).is_err());
    }

    /// Forecasts made by Python Prophet 1.5.0 for the last 30 days of
    /// `daily_univariate_ts.csv`, after fitting to the rest.
    /// See `matches_python_prophet`.
    mod python {
        pub(super) const LINEAR: &[f64] = &[
            68.16497344246251,
            68.1228336478103,
            68.30280772330096,
            68.49696927559116,
            68.93480790774717,
            68.91869373894764,
            68.89266811309176,
            69.07264218858455,
            69.26680374087474,
            69.70464237303172,
            69.68852820423385,
            69.66250257837582,
            69.84247665386755,
            70.03663820615894,
            70.47447683831467,
            70.45836266952008,
            70.43233704366243,
            70.61231111915191,
            70.80647267144312,
            71.24431130359935,
            71.22819713480342,
            71.20217150894389,
            71.38214558443546,
            71.5763071367271,
            72.01414576888389,
            71.99803160008514,
            72.15198004971849,
            72.34614160201069,
            72.78398023416685,
            72.76786606536969,
        ];
        pub(super) const MULTIPLICATIVE: &[f64] = &[
            68.88245295099752,
            68.30111714078414,
            68.80485729446046,
            68.9737111103381,
            69.7336670467355,
            69.58689737786646,
            69.13922912405233,
            69.64767315497176,
            69.81711943482705,
            70.58488114244906,
            70.43484125835316,
            69.9773411071977,
            70.49048901550573,
            70.660527759317,
            71.43609523825508,
            71.28278513883696,
            70.81545309020983,
            71.3333048759696,
            71.503936083807,
            72.28730933399223,
            72.13072901944501,
            71.65356507348221,
            72.17612073648206,
            72.34734440829628,
            73.13852342970404,
            72.97867290019063,
            73.01893659701801,
            73.19075273278519,
            73.98973752551171,
            73.82661678080926,
        ];
        pub(super) const LOGISTIC: &[f64] = &[
            66.97143133839283,
            66.78765360082608,
            66.96212423601509,
            67.06444462102182,
            67.5180677297996,
            67.50954718068176,
            67.32383119736419,
            67.49570023313758,
            67.59542442088085,
            68.04645681366299,
            68.03535110773765,
            67.84191377050342,
            68.01122064168878,
            68.10838859587193,
            68.55687075696876,
            68.54322089091949,
            68.34218818222087,
            68.508975853331,
            68.60363101018596,
            69.04960683952775,
            69.03345716899892,
            68.824964810835,
            68.98927938135051,
            69.08146825676549,
            69.52498467891331,
            69.50638252944978,
            69.45246515145648,
            69.54223696207892,
            69.98334354946465,
            69.96233884191231,
        ];
        pub(super) const FLAT: &[f64] = &[
            36.24948176060054,
            35.99986714072938,
            36.36556621976747,
            35.85194613958111,
            36.24948176060144,
            36.207053966437655,
            35.99986714072931,
            36.36556621976725,
            35.85194613958131,
            36.24948176060095,
            36.207053966437975,
            35.99986714073,
            36.36556621976745,
            35.85194613958135,
            36.24948176060089,
            36.207053966438295,
            35.99986714072964,
            36.36556621976782,
            35.85194613958139,
            36.24948176060178,
            36.20705396643731,
            35.99986714072958,
            36.365566219767594,
            35.851946139580996,
            36.2494817606013,
            36.20705396643756,
            36.36556621976779,
            35.851946139581194,
            36.24948176060123,
            36.207053966439126,
        ];
    }

    /// Forecasts made by Python Prophet 1.5.0 for days 61 to 65 of
    /// `daily_univariate_ts.csv`, after fitting to the first 60 days,
    /// which Prophet does with Newton's method.
    mod python_newton {
        pub(super) const LINEAR: &[f64] = &[
            20.0883620024919,
            19.835671275321843,
            19.754883687136946,
            20.098268390404918,
            19.011644236168802,
        ];
        pub(super) const MULTIPLICATIVE: &[f64] = &[
            19.01034132538975,
            18.90614190315067,
            18.71883724381814,
            18.489615806156635,
            17.5623429201887,
        ];
        pub(super) const LOGISTIC: &[f64] = &[
            16.58438810373015,
            15.832615416336417,
            15.24040738516414,
            15.03497499271537,
            12.129859504150389,
        ];
        pub(super) const FLAT: &[f64] = &[
            28.313214668262404,
            28.10168948536016,
            28.300714626275592,
            28.995273068258733,
            28.16821513039011,
        ];
    }

    /// Fits each kind of model to `train` and checks it forecasts `test`
    /// like Python Prophet, to within `tolerance` of the data's range.
    fn assert_matches_python(
        train: crate::TrainingData,
        test: crate::TrainingData,
        optimize_opts: OptimizeOpts,
        [linear, multiplicative, logistic, flat]: [&[f64]; 4],
        tolerance: f64,
    ) {
        use crate::{FeatureMode, GrowthType, PredictionData, Prophet, ProphetOptions};
        let cases = [
            ("linear", ProphetOptions::default(), linear),
            (
                "multiplicative",
                ProphetOptions {
                    seasonality_mode: FeatureMode::Multiplicative,
                    ..Default::default()
                },
                multiplicative,
            ),
            (
                "logistic",
                ProphetOptions {
                    growth: GrowthType::Logistic,
                    ..Default::default()
                },
                logistic,
            ),
            (
                "flat",
                ProphetOptions {
                    growth: GrowthType::Flat,
                    ..Default::default()
                },
                flat,
            ),
        ];
        let range = train.y.iter().copied().fold(f64::NEG_INFINITY, f64::max)
            - train.y.iter().copied().fold(f64::INFINITY, f64::min);
        for (name, opts, expected) in cases {
            let mut train = train.clone();
            let mut predict = PredictionData::new(test.ds.clone());
            if opts.growth == GrowthType::Logistic {
                let n = train.len();
                train = train.with_cap(vec![80.0; n]).unwrap();
                predict = predict.with_cap(vec![80.0; test.len()]).unwrap();
            }
            let mut prophet = Prophet::new(opts, NativeOptimizer::new());
            prophet.fit(train, optimize_opts.clone()).unwrap();
            let actual = prophet.predict(predict).unwrap().yhat.point;
            let max_diff = actual
                .iter()
                .zip(expected)
                .map(|(a, e)| (a - e).abs())
                .fold(0.0, f64::max);
            assert!(
                max_diff < tolerance * range,
                "{name}: forecasts differ from Python Prophet by up to {max_diff}"
            );
        }
    }

    /// The fitted model should forecast like Python Prophet.
    ///
    /// L-BFGS on Prophet's objective is sensitive to rounding (see
    /// `test_stan::same_steps_as_stan`), so the forecasts can't match
    /// exactly: Stan compiled to WebAssembly differs from Python by up to
    /// about 1.2% of the data's range on these cases.
    #[test]
    fn matches_python_prophet() {
        use crate::testdata::{daily_univariate_ts, train_test_splitn};
        let (train, test) = train_test_splitn(daily_univariate_ts(), 30);
        let expected = [
            python::LINEAR,
            python::MULTIPLICATIVE,
            python::LOGISTIC,
            python::FLAT,
        ];
        assert_matches_python(train, test, Default::default(), expected, 0.01);
    }

    /// With Newton's method, as Python Prophet uses for fewer than 100 points.
    ///
    /// Its steps match Stan's to about 1e-9 for at least the first 10
    /// iterations, from Prophet's inputs for these cases, but like L-BFGS
    /// its final estimates only agree approximately.
    #[test]
    fn matches_python_prophet_newton() {
        use crate::testdata::daily_univariate_ts;
        let data = daily_univariate_ts();
        let (train, test) = (data.clone().head(60), data.head(65).tail(5));
        let opts = OptimizeOpts {
            algorithm: Some(Algorithm::Newton),
            ..Default::default()
        };
        let expected = [
            python_newton::LINEAR,
            python_newton::MULTIPLICATIVE,
            python_newton::LOGISTIC,
            python_newton::FLAT,
        ];
        assert_matches_python(train, test, opts, expected, 0.01);
    }
}

/// Tests comparing against the Stan model compiled to WebAssembly.
#[cfg(all(test, feature = "wasmstan"))]
mod test_stan {
    use std::sync::{Arc, Mutex};

    use super::*;
    use crate::{
        testdata::daily_univariate_ts, wasmstan::WasmstanOptimizer, FeatureMode, GrowthType,
        Prophet, ProphetOptions,
    };

    type Call = (InitialParams, Data, OptimizedParams);

    /// Records the inputs and outputs of the wasmstan optimizer.
    #[derive(Debug)]
    struct Recorder(WasmstanOptimizer, Arc<Mutex<Option<Call>>>);

    impl Optimizer for Recorder {
        fn optimize(
            &self,
            init: &InitialParams,
            data: &Data,
            opts: &OptimizeOpts,
        ) -> Result<OptimizedParams, Error> {
            let out = self.0.optimize(init, data, opts)?;
            *self.1.lock().unwrap() = Some((init.clone(), data.clone(), out.clone()));
            Ok(out)
        }
    }

    fn pack(p: &OptimizedParams) -> Vec<f64> {
        let mut x = vec![p.k, p.m];
        x.extend(&p.delta);
        x.extend(&p.beta);
        x.push(f64::from(p.sigma_obs).ln());
        x
    }

    /// `NativeOptimizer` is a port of Stan's L-BFGS, so from the same
    /// starting point it should take the same steps as Stan, up to rounding,
    /// when it optimizes `beta` along with the other parameters as Stan does
    /// (see `Model::solve_beta`).
    ///
    /// Newton isn't compared: its line search relies on catching the
    /// exception Stan throws when a trial step is out of bounds, and
    /// prophet-wasmstan is built without exception support, so it aborts.
    ///
    /// Rounding differences grow quickly (by about 1e-9 after 40 iterations,
    /// and 1e-3 after 80), because each step depends on the signs of many
    /// changepoint deltas that sit at the kink of their Laplace prior.
    /// So this compares the early steps; final estimates only agree
    /// approximately, as they would between two builds of Stan.
    #[test]
    fn same_steps_as_stan() {
        let data = daily_univariate_ts();
        let n = data.len();
        let cases = [
            ("linear", ProphetOptions::default(), data.clone()),
            (
                "multiplicative",
                ProphetOptions {
                    seasonality_mode: FeatureMode::Multiplicative,
                    ..Default::default()
                },
                data.clone(),
            ),
            (
                "logistic",
                ProphetOptions {
                    growth: GrowthType::Logistic,
                    ..Default::default()
                },
                data.clone().with_cap(vec![80.0; n]).unwrap(),
            ),
            (
                "flat",
                ProphetOptions {
                    growth: GrowthType::Flat,
                    ..Default::default()
                },
                data.clone(),
            ),
        ];
        for (name, opts, data) in cases {
            for iter in [1, 5, 20, 40] {
                let call = Arc::new(Mutex::new(None));
                let optimize_opts = OptimizeOpts {
                    iter: Some(iter),
                    ..Default::default()
                };
                let mut prophet = Prophet::new(
                    opts.clone(),
                    Recorder(WasmstanOptimizer::new(), call.clone()),
                );
                prophet.fit(data.clone(), optimize_opts.clone()).unwrap();
                let (init, stan_data, stan) = call.lock().unwrap().take().unwrap();
                // Stan optimizes `beta` along with everything else.
                let native = optimize(&init, &stan_data, &optimize_opts, false).unwrap();
                let max_diff = pack(&stan)
                    .iter()
                    .zip(pack(&native))
                    .map(|(s, n)| (s - n).abs())
                    .fold(0.0, f64::max);
                assert!(
                    max_diff < 1e-7,
                    "{name}, {iter} iterations: parameters differ from Stan's by up to {max_diff}"
                );
                let trend_diff = stan
                    .trend
                    .iter()
                    .zip(&native.trend)
                    .map(|(s, n)| (s - n).abs())
                    .fold(0.0, f64::max);
                assert!(
                    trend_diff < 1e-7,
                    "{name}, {iter} iterations: trends differ"
                );
            }
        }
    }
}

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

use std::{collections::VecDeque, sync::Mutex};

use rand::{rngs::StdRng, Rng, RngExt, SeedableRng};
use statrs::distribution::Normal;

use crate::{
    features::DistinctRows,
    nuts,
    optimizer::{
        Algorithm, Data, Error, InitialParams, OptimizeOpts, OptimizedParams, Optimizer,
        SampleOpts, Samples, TrendIndicator,
    },
};

/// An [`Optimizer`] for the Prophet model written in pure Rust.
///
/// This has no dependencies beyond this crate, works on every target
/// (including WebAssembly), and is much smaller and faster than the
/// Stan-based optimizers, while finding essentially the same optimum.
///
/// The L-BFGS (the default) and Newton algorithms are implemented, ported
/// from Stan. If BFGS is requested a warning is logged and L-BFGS is used.
/// The defaults are Stan's, except that for a logistic trend with at least
/// 10,000 points L-BFGS keeps a longer history and optimizes the
/// changepoints' rate adjustments in a form without the kink in their prior:
/// see [`OptimizeOpts::history_size`] and [`OptimizeOpts::split_delta`].
///
/// Results match Stan's closely but not exactly. L-BFGS amplifies rounding
/// differences on Prophet's objective, whose Laplace prior on the changepoints
/// is not smooth, so even different builds of Stan disagree slightly about
/// the optimum. Predictions typically differ by well under 1% of the range
/// of the data. Fits of long logistic trends usually end closer to the
/// optimum than Stan's, and avoid its rare stops far short of it.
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

/// When sampling the collapsed density, how many warmup iterations every
/// chain runs before any far behind the best is moved to it, or half the
/// warmup if that's fewer. With at least 150 warmup iterations, that's the
/// end of Stan's initial stage of warmup, before the metric is first adapted.
const RESCUE_AT: u32 = 75;
/// Over how many of those iterations to compare the chains' potentials.
const RESCUE_TAIL: usize = 25;
/// How much higher a chain's mean potential must be than the best chain's
/// for it to count as far behind, in nats.
const RESCUE_MARGIN: f64 = 20.0;
/// The most parameters for which the sampler sets up dense matrices of them,
/// to whiten the model or integrate out `beta`. Those take memory in the
/// square of their number and time in its cube: 8 MB at this size.
const MAX_DENSE: usize = 1_000;

impl Optimizer for NativeOptimizer {
    fn optimize(
        &self,
        init: &InitialParams,
        data: &Data,
        opts: &OptimizeOpts,
    ) -> Result<OptimizedParams, Error> {
        if opts.algorithm == Some(Algorithm::Bfgs) {
            tracing::warn!("NativeOptimizer does not implement BFGS; using L-BFGS instead");
        }
        let mut model = Model::new(data, opts.jacobian.unwrap_or(false))?;
        let x0 = initial_point(init, &model.inputs)?;

        let settings = Settings::for_data(opts, data);
        let split = Split::new(&model.inputs);
        let mut func = |x: &[f64], g: &mut [f64]| model.eval(x, g);
        let x = if opts.algorithm == Some(Algorithm::Newton) {
            newton(&mut func, x0, settings.max_iter)?
        } else if settings.split_delta {
            split.minimize(&mut func, &x0, &settings)?
        } else {
            minimize(&mut func, x0, &settings)?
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

    /// Sample with a port of Stan's No-U-Turn sampler, as CmdStan's
    /// `sample` method does by default: see [`SampleOpts`] for the options.
    ///
    /// As in Stan, `sigma_obs` is sampled on the log scale with the
    /// Jacobian adjustment. Chains run in parallel threads, except on
    /// WebAssembly where they run one after another.
    ///
    /// Unlike Stan, with a linear or flat trend and only additive features
    /// the sampler runs in coordinates whitened by the curvature of the log
    /// density at its mode, which is found first with L-BFGS. The trend and
    /// low-order seasonality terms are often strongly correlated, which
    /// Stan's diagonal metric can't adapt to: most transitions then hit the
    /// maximum tree depth, and the chains explore the posterior slowly.
    /// Whitening removes the correlations, so sampling takes a fraction of
    /// the gradient evaluations and the draws are much less correlated. The
    /// posterior is the same, but the draws for a given seed differ from
    /// Stan's.
    ///
    /// With a logistic trend and only additive features, the curvature at the
    /// mode doesn't describe the posterior well, so `beta` is integrated out
    /// instead: the sampler draws the other parameters from their marginal
    /// posterior, then each draw's `beta` from its normal posterior given
    /// them. The marginal posterior often has modes much poorer than the
    /// best, such as ones in which the changepoints' rate adjustments rather
    /// than `k` and `m` carry the trend, and a chain that falls into one
    /// rarely leaves it. So unless [`SampleOpts::disperse_starts`] is
    /// `false`, the chains don't all start from `init`: the first starts
    /// where `k`, `m` and `sigma_obs` fit best with the rate adjustments held
    /// at `init`'s, found with L-BFGS, and the others from `k` and `m` drawn
    /// uniformly from (-2, 2), the range of Stan's random initial values.
    /// Unless [`SampleOpts::rescue_chains`] is `false`, after the first 75
    /// warmup iterations, or half the warmup if that's fewer, any chain whose
    /// log density is far below the best chain's is moved to the best chain's
    /// position, with a warning. Either way, a warning is logged if any
    /// chain's draws end up far below the best's.
    ///
    /// The sampler doesn't whiten a model with more than 1,000 parameters,
    /// nor integrate out more than 1,000 coefficients of `beta`, and warns
    /// instead: setting them up would take too much memory and time.
    fn sample(
        &self,
        init: &InitialParams,
        data: &Data,
        opts: &SampleOpts,
    ) -> Result<Samples, Error> {
        let model = Model::new(data, true)?;
        let x0 = initial_point(init, &model.inputs)?;
        let delta = opts.adapt_delta.unwrap_or(0.8);
        if !(delta > 0.0 && delta < 1.0) {
            return Err(Error::string(format!(
                "adapt_delta must be between 0 and 1, got {delta}"
            )));
        }
        let (chains, max_depth) = (opts.chains.unwrap_or(4), opts.max_treedepth.unwrap_or(10));
        if chains == 0 || max_depth == 0 || opts.samples == Some(0) {
            return Err(Error::static_str(
                "chains, samples and max_treedepth must be positive",
            ));
        }
        let settings = nuts::Settings {
            warmup: opts.warmup.unwrap_or(1000),
            samples: opts.samples.unwrap_or(1000),
            max_depth,
            delta,
        };
        // Seed each chain from a generator seeded with `seed`, so runs with
        // different seeds don't share chains: first its sampler, then its
        // draws of `beta` if those are integrated out.
        let mut seeds = StdRng::seed_from_u64(opts.seed.unwrap_or_else(rand::random));
        let seeds = (0..2 * chains)
            .map(|_| seeds.next_u64())
            .collect::<Vec<_>>();
        let collapsed = Collapsed::new(data, &model);
        let whitening = Whitening::new(&model, &x0);
        // Chains on the collapsed density can settle in a much poorer mode
        // than the best, so they start from different points, all run to the
        // end of the first stage of warmup, then any far behind the best are
        // moved to it.
        let disperse = collapsed.is_some() && opts.disperse_starts.unwrap_or(true);
        let rescue_at = if collapsed.is_some() && opts.rescue_chains.unwrap_or(true) {
            RESCUE_AT.min(settings.warmup / 2)
        } else {
            0
        };
        let start = match (&collapsed, &whitening) {
            (Some(c), _) if disperse => c.start(&x0),
            (Some(c), _) => c.without_beta(&x0),
            (None, Some(w)) => w.phi(&x0),
            (None, None) => x0.clone(),
        };
        let (collapsed_ref, whitening_ref) = (collapsed.as_ref(), whitening.as_ref());
        let begin = |chain: u32| {
            let mut model = model.clone();
            let mut collapsed = collapsed_ref.cloned();
            let mut theta = vec![0.0; x0.len()];
            let potential = move |x: &[f64], g: &mut [f64]| match (&mut collapsed, whitening_ref) {
                (Some(c), _) => c.eval(x, g),
                (None, Some(w)) => {
                    w.theta(x, &mut theta);
                    let f = model.eval(&theta, g)?;
                    w.gradient(g);
                    Some(f)
                }
                (None, None) => model.eval(x, g),
            };
            let mut rng = StdRng::seed_from_u64(seeds[chain as usize]);
            let mut start = start.clone();
            if disperse && chain > 0 {
                for i in [K, M] {
                    start[i] = rng.random_range(-2.0..2.0);
                }
            }
            // `Error` isn't `Send`, so errors cross the thread boundary as strings.
            nuts::start(potential, rng, &start, &settings).map_err(|e| e.to_string())
        };
        // The draws of the full parameters, from those sampled.
        let complete = |chain: u32, mut chain_draws: nuts::Chain| {
            if let Some(w) = whitening_ref {
                let mut theta = vec![0.0; x0.len()];
                for draw in chain_draws.draws.chunks_exact_mut(x0.len()) {
                    theta.copy_from_slice(draw);
                    w.theta(&theta, draw);
                }
            }
            if let Some(collapsed) = collapsed_ref {
                let mut collapsed = collapsed.clone();
                let mut rng = StdRng::seed_from_u64(seeds[(chains + chain) as usize]);
                chain_draws.draws = chain_draws
                    .draws
                    .chunks_exact(start.len())
                    .flat_map(|draw| collapsed.complete(draw, &mut rng))
                    .collect();
            }
            chain_draws
        };
        let mut rescued_chains = 0;
        let chains = if rescue_at > 0 {
            let mut warmups = run_chains(chains, |chain| {
                let mut warmup = begin(chain)?;
                warmup
                    .run(rescue_at, &settings)
                    .map_err(|e| e.to_string())?;
                Ok(warmup)
            })
            .into_iter()
            .collect::<Result<Vec<_>, String>>()
            .map_err(Error::string)?;
            let tail = RESCUE_TAIL.min(rescue_at as usize);
            for chain in nuts::rescue(&mut warmups, tail, RESCUE_MARGIN) {
                rescued_chains += 1;
                tracing::warn!(
                    "moved chain {chain}, whose log density was more than {RESCUE_MARGIN:.0} \
                     below the best chain's after {rescue_at} warmup iterations, to the best \
                     chain's position; set rescue_chains to false to keep the chains independent"
                );
            }
            let warmups: Vec<_> = warmups.into_iter().map(|w| Mutex::new(Some(w))).collect();
            run_chains(chains, |chain| {
                let warmup = warmups[chain as usize]
                    .lock()
                    .expect("not poisoned")
                    .take()
                    .expect("each chain runs once");
                let chain_draws = warmup.finish(&settings).map_err(|e| e.to_string())?;
                Ok(complete(chain, chain_draws))
            })
        } else {
            // Each chain runs to the end at once, so where chains run one
            // after another, as on WebAssembly, only one's state is held.
            run_chains(chains, |chain| {
                let chain_draws = begin(chain)?.finish(&settings).map_err(|e| e.to_string())?;
                Ok(complete(chain, chain_draws))
            })
        }
        .into_iter()
        .collect::<Result<Vec<_>, String>>()
        .map_err(Error::string)?;

        for (i, c) in chains.iter().enumerate() {
            tracing::debug!(
                chain = i,
                whitened = whitening.is_some(),
                collapsed = collapsed.is_some(),
                stepsize = c.stepsize,
                n_leapfrog = c.n_leapfrog,
                "finished sampling"
            );
        }
        if collapsed.is_some() {
            let best = chains
                .iter()
                .map(|c| c.mean_potential)
                .fold(f64::INFINITY, f64::min);
            for (i, c) in chains.iter().enumerate() {
                let gap = c.mean_potential - best;
                if gap > RESCUE_MARGIN {
                    tracing::warn!(
                        "chain {i}'s draws have a log density {gap:.0} lower on average than \
                         the best chain's, so it may have sampled a poorer mode than the others"
                    );
                }
            }
        }
        let n_draws = chains.len() * settings.samples as usize;
        let divergences: u32 = chains.iter().map(|c| c.divergences).sum();
        if divergences > 0 {
            tracing::warn!(
                "{divergences} of {n_draws} draws ended in a divergence; \
                 increasing adapt_delta may remove them"
            );
        }
        let max_depth_hits: u32 = chains.iter().map(|c| c.max_depth_hits).sum();
        if max_depth_hits > 0 {
            tracing::warn!(
                "{max_depth_hits} of {n_draws} draws hit the maximum tree depth of {}",
                settings.max_depth
            );
        }

        let inputs = &model.inputs;
        let mut samples = Samples {
            k: Vec::with_capacity(n_draws),
            m: Vec::with_capacity(n_draws),
            sigma_obs: Vec::with_capacity(n_draws),
            delta: Vec::with_capacity(n_draws),
            beta: Vec::with_capacity(n_draws),
            divergences,
            max_treedepth_hits: max_depth_hits,
            rescued_chains,
        };
        for draw in chains.iter().flat_map(|c| c.draws.chunks_exact(x0.len())) {
            let p = inputs.unpack(draw);
            let sigma_obs = p.log_sigma.exp();
            samples.k.push(p.k);
            samples.m.push(p.m);
            samples.sigma_obs.push(sigma_obs.try_into().map_err(|_| {
                Error::string(format!("sampling produced invalid sigma_obs {sigma_obs}"))
            })?);
            samples.delta.push(p.delta.to_vec());
            samples.beta.push(p.beta.to_vec());
        }
        Ok(samples)
    }
}

/// The columns `X[:, k] * indicators[k]` that aren't all zero, as `(k, column)`.
fn feature_columns(data: &Data, indicators: &[i32]) -> Vec<(usize, Vec<f64>)> {
    let n_regressors = indicators.len();
    indicators
        .iter()
        .enumerate()
        .filter(|(_, &s)| s != 0)
        .map(|(k, &s)| {
            let scale = f64::from(s);
            let column: Vec<f64> = data
                .X
                .iter()
                .skip(k)
                .step_by(n_regressors)
                .map(|x| x * scale)
                .collect();
            (k, column)
        })
        .filter(|(_, col)| col.iter().any(|&x| x != 0.0))
        .collect()
}

/// The parameter vector for `init`.
fn initial_point(init: &InitialParams, inputs: &Inputs<'_>) -> Result<Vec<f64>, Error> {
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
    Ok(x0)
}

/// An affine change of variables for sampling, `theta = center + L^-T phi`,
/// where `L L'` is the Hessian of the negative log density at its mode,
/// `center`.
///
/// With a linear or flat trend and only additive features, the log density
/// is Gaussian in every parameter apart from the changepoints (whose Laplace
/// priors have a kink at zero) and `sigma_obs`. Its parameters are strongly
/// correlated, though: over a year or two of data, low-order seasonality terms
/// trade off against the trend's offset and slope, with only their wide priors
/// to hold them. Stan's diagonal metric can't follow such a ridge, so most
/// transitions hit the maximum tree depth and the chains barely move along it.
/// In `phi` the posterior is close to a standard normal, so the sampler isn't
/// slowed by the correlations, and the draws are mapped back to `theta`.
///
/// This changes how the posterior is explored, not the posterior. It isn't
/// used for logistic trends or multiplicative features, where the curvature at
/// the mode doesn't describe the posterior's shape well.
#[derive(Debug, Clone)]
struct Whitening {
    center: Vec<f64>,
    /// `L`, lower triangular, row-major.
    l: Vec<f64>,
}

impl Whitening {
    /// The whitening for `model`, the density to sample, if its likelihood is
    /// projected. Returns `None` if finding the mode or factoring the Hessian
    /// fails, so the sampler runs in the original parameters instead.
    fn new(model: &Model<'_>, x0: &[f64]) -> Option<Self> {
        let Likelihood::Projected(projected) = &model.likelihood else {
            return None;
        };
        if x0.len() > MAX_DENSE {
            tracing::warn!(
                "sampling without whitening, which may mix slowly: the model has {} \
                 parameters, more than {MAX_DENSE}",
                x0.len()
            );
            return None;
        }
        let mut m = model.clone();
        let center = minimize(
            &mut |x: &[f64], g: &mut [f64]| m.eval(x, g),
            x0.to_vec(),
            &Settings::new(&Default::default()),
        )
        .inspect_err(|e| {
            tracing::warn!("sampling without whitening, which may mix slowly: no mode found: {e}")
        })
        .ok()?;
        let n = center.len();
        let hessian = projected.hessian(&model.inputs, &center);
        let Some(cholesky) =
            nalgebra::Cholesky::new(nalgebra::DMatrix::from_row_slice(n, n, &hessian))
        else {
            tracing::warn!(
                "sampling without whitening, which may mix slowly: \
                 the Hessian at the mode isn't positive definite"
            );
            return None;
        };
        let l = cholesky.l();
        tracing::debug!("sampling in coordinates whitened by the Hessian at the mode");
        Some(Self {
            center,
            l: (0..n * n).map(|i| l[(i / n, i % n)]).collect(),
        })
    }

    /// `phi` for `theta`: `L' (theta - center)`.
    fn phi(&self, theta: &[f64]) -> Vec<f64> {
        let n = self.center.len();
        (0..n)
            .map(|i| {
                (i..n)
                    .map(|j| self.l[j * n + i] * (theta[j] - self.center[j]))
                    .sum()
            })
            .collect()
    }

    /// Write `theta` for `phi`, solving `L' (theta - center) = phi`.
    fn theta(&self, phi: &[f64], theta: &mut [f64]) {
        let n = self.center.len();
        for i in (0..n).rev() {
            let sum: f64 = (i + 1..n).map(|j| self.l[j * n + i] * theta[j]).sum();
            theta[i] = (phi[i] - sum) / self.l[i * n + i];
        }
        for (t, c) in theta.iter_mut().zip(&self.center) {
            *t += c;
        }
    }

    /// Turn a gradient with respect to `theta` into one with respect to
    /// `phi`, `L^-1 grad`, in place.
    fn gradient(&self, grad: &mut [f64]) {
        let n = self.center.len();
        for i in 0..n {
            let sum: f64 = (0..i).map(|j| self.l[i * n + j] * grad[j]).sum();
            grad[i] = (grad[i] - sum) / self.l[i * n + i];
        }
    }
}

/// The density with `beta` integrated out, for sampling a logistic trend with
/// only additive features.
///
/// With only additive features the mean, `trend + X beta`, is linear in
/// `beta`, so given the other parameters `beta` is normal: its precision is
/// `H = X'X / sigma^2 + Sigma^-1` for its prior covariance `Sigma`, and its
/// mean is `beta_hat = H^-1 X' (y - trend) / sigma^2`. Integrating it out
/// leaves a density over `[k, m, delta, log(sigma_obs)]`: up to a constant,
/// the joint density at `beta_hat`, divided by `sqrt(det(H))`. The sampler
/// samples that, then draws `beta` from its normal for each draw.
///
/// That removes the correlations between the trend and low-order seasonality
/// terms from what the sampler explores, which is what makes chains on the
/// joint density so slow. Whitening (see [`Whitening`]) removes them too for
/// linear and flat trends, for less work per step, but not for a logistic
/// trend, whose curvature at the mode doesn't describe its posterior well.
///
/// With `W = Sigma^(1/2)` and the singular value decomposition `X W = U S V'`,
/// `W X'X W = V Lambda V'` with `Lambda = S^2`, and `H = W^-1 V (I + Lambda /
/// sigma^2) V' W^-1`, so with `B = W V`, `beta_hat = B (Lambda + sigma^2)^-1
/// B' X' (y - trend)` and `det(H) = det(Sigma)^-1 prod(1 + lambda / sigma^2)`,
/// for any `sigma`.
#[derive(Debug, Clone)]
struct Collapsed<'a> {
    inputs: Inputs<'a>,
    /// The index of each additive feature that isn't all zero: the columns
    /// of `X`.
    features: Vec<usize>,
    /// With `X W = Q R` and `R = U S V'`, the columns of `P = Q U`, which are
    /// orthonormal, so `X W = P S V'`. Only `P`'s first `n` rows: the rest
    /// pad `X W`.
    p: Vec<Vec<f64>>,
    /// `S`: the singular values of `X W`.
    s: Vec<f64>,
    /// `B = W V`, column-major, with a row for each of `features`.
    b: Vec<f64>,
    /// The eigenvalues of `W X'X W`: the squares of `S`.
    lambda: Vec<f64>,
    /// Scratch space: the residuals `y - trend`, then `y - trend - X beta_hat`.
    resid: Vec<f64>,
    /// Scratch space: the derivative of the trend at each point with respect
    /// to the argument of its inverse logit.
    dtrend: Vec<f64>,
}

impl<'a> Collapsed<'a> {
    /// The collapsed density for `model`, if it has a logistic trend and only
    /// additive features.
    fn new(data: &Data, model: &Model<'a>) -> Option<Self> {
        let inputs = &model.inputs;
        match &model.likelihood {
            Likelihood::Direct(direct)
                if inputs.trend_indicator == TrendIndicator::Logistic
                    && direct.multiplicative.is_empty() => {}
            _ => return None,
        }
        let additive = feature_columns(data, &data.s_a);
        if additive.is_empty() {
            // There's no `beta` to integrate out.
            return None;
        }
        let q = additive.len();
        if q > MAX_DENSE {
            tracing::warn!(
                "sampling beta rather than integrating it out, which may mix slowly: \
                 it has {q} coefficients, more than {MAX_DENSE}"
            );
            return None;
        }
        let w: Vec<f64> = additive
            .iter()
            .map(|(k, _)| inputs.beta_precision[*k].sqrt().recip())
            .collect();
        let n = inputs.y.len();
        // `X W`, with rows of zeros below if it has fewer rows than columns,
        // so that its `R` is square.
        let mut xw = nalgebra::DMatrix::zeros(n.max(q), q);
        for (j, ((_, column), w)) in additive.iter().zip(&w).enumerate() {
            for (i, x) in column.iter().enumerate() {
                xw[(i, j)] = x * w;
            }
        }
        // `X W` and its `R` have the same singular values and right singular
        // vectors. Forming `W X'X W` instead would square its condition
        // number, and could round away directions that the data identify.
        let qr = xw.qr();
        let r = qr.r();
        // The SVD doesn't end on a matrix that isn't finite, which `X W` can
        // give, or its QR decomposition if it overflows: leave that to the
        // joint density, which reports it.
        if !r.iter().all(|v| v.is_finite()) {
            return None;
        }
        let svd = nalgebra::SVD::new_unordered(r, true, true);
        let u = svd.u.expect("U is computed");
        let v_t = svd.v_t.expect("V is computed");
        let pm = qr.q() * u;
        Some(Self {
            inputs: inputs.clone(),
            b: (0..q * q)
                .map(|ji| w[ji % q] * v_t[(ji / q, ji % q)])
                .collect(),
            lambda: svd.singular_values.iter().map(|s| s * s).collect(),
            s: svd.singular_values.iter().copied().collect(),
            p: (0..q)
                .map(|j| pm.column(j).rows(0, n).iter().copied().collect())
                .collect(),
            features: additive.into_iter().map(|(k, _)| k).collect(),
            resid: vec![0.0; n],
            dtrend: vec![0.0; n],
        })
    }

    /// Where to start sampling, given a point `x0` of the full parameters:
    /// `x0` without `beta`, with `k`, `m` and `log(sigma_obs)` moved to the
    /// mode of the density with the rate adjustments held at `x0`'s, if
    /// L-BFGS finds it.
    ///
    /// Prophet's initial `k` and `m` come from the first and last
    /// observations, which seasonality can put far from the trend, and the
    /// rate adjustments can mimic the trend, in modes much poorer than the
    /// one in which `k` and `m` carry it. Holding them still keeps L-BFGS
    /// out of those.
    fn start(&self, x0: &[f64]) -> Vec<f64> {
        let log_sigma = DELTA + self.inputs.n_changepoints;
        let mut start = self.without_beta(x0);
        let fitted = [K, M, log_sigma];
        let (mut density, mut x) = (self.clone(), start.clone());
        let mut grad = vec![0.0; x.len()];
        let mut func = |z: &[f64], g: &mut [f64]| {
            for (&i, &v) in fitted.iter().zip(z) {
                x[i] = v;
            }
            let f = density.eval(&x, &mut grad)?;
            for (g, &i) in g.iter_mut().zip(&fitted) {
                *g = grad[i];
            }
            Some(f)
        };
        let z0 = fitted.iter().map(|&i| start[i]).collect();
        match minimize(&mut func, z0, &Settings::new(&OptimizeOpts::default())) {
            Ok(z) => {
                for (&i, v) in fitted.iter().zip(z) {
                    start[i] = v;
                }
            }
            Err(e) => tracing::warn!(
                "starting the first chain at the initial values, which may be in a poor mode: \
                 no fit of the trend found: {e}"
            ),
        }
        start
    }

    /// `x0`, a point of the full parameters, without `beta`.
    fn without_beta(&self, x0: &[f64]) -> Vec<f64> {
        let log_sigma = DELTA + self.inputs.n_changepoints;
        [&x0[..log_sigma], &x0[x0.len() - 1..]].concat()
    }

    /// The parameters at `x = [k, m, delta, log(sigma_obs)]`.
    fn unpack<'x>(&self, x: &'x [f64]) -> Params<'x> {
        let n_changepoints = self.inputs.n_changepoints;
        Params {
            k: x[K],
            m: x[M],
            delta: &x[DELTA..DELTA + n_changepoints],
            beta: &[],
            log_sigma: x[DELTA + n_changepoints],
        }
    }

    /// Write `y - trend` and the trend's derivatives into the scratch space,
    /// then return `B' beta_hat`, and the trend's segments.
    fn conditional_mean(&mut self, p: &Params<'_>, sigma2: f64) -> (Vec<f64>, Segments) {
        let inputs = &self.inputs;
        let seg = inputs.segments(p);
        for c in 0..=inputs.n_changepoints {
            let (rate, offset) = (seg.rate[c], seg.offset[c]);
            for i in inputs.segment(c) {
                let s = inv_logit(rate * (inputs.t[i] - offset));
                self.resid[i] = inputs.y[i] - inputs.cap[i] * s;
                self.dtrend[i] = inputs.cap[i] * s * (1.0 - s);
            }
        }
        // c = (S^2 + sigma^2)^-1 S P' resid. Projecting onto `P`, which is
        // orthonormal, rather than forming `X' resid` and rotating it, keeps
        // the rounding in `X`'s scale out of the directions the data can't
        // identify, where the denominator would amplify it.
        let c = self
            .p
            .iter()
            .zip(&self.s)
            .map(|(p, s)| s * dot_lanes(p, &self.resid) / (s * s + sigma2))
            .collect();
        (c, seg)
    }

    /// `B c`: the coefficient of each of `features`, for `c` in the
    /// coordinates of `B`.
    fn beta(&self, c: &[f64]) -> Vec<f64> {
        let q = c.len();
        let mut beta = vec![0.0; q];
        for (j, c) in c.iter().enumerate() {
            axpy(*c, &self.b[j * q..(j + 1) * q], &mut beta);
        }
        beta
    }

    /// The negative log density (up to a constant) at
    /// `x = [k, m, delta, log(sigma_obs)]`, writing its gradient into `grad`.
    fn eval(&mut self, x: &[f64], grad: &mut [f64]) -> Option<f64> {
        let p = self.unpack(x);
        let sigma2 = (2.0 * p.log_sigma).exp();
        let (c, seg) = self.conditional_mean(&p, sigma2);
        let inputs = &self.inputs;
        // At beta_hat = B c: X beta_hat = P S c, and beta_hat's prior term
        // is |W^-1 B c|^2 / 2 = |c|^2 / 2, since W^-1 B = V is orthogonal.
        let mut prior_beta = 0.0;
        for ((p, s), c) in self.p.iter().zip(&self.s).zip(&c) {
            axpy(-s * c, p, &mut self.resid);
            prior_beta += 0.5 * c * c;
        }
        let rss = dot_lanes(&self.resid, &self.resid);

        // The joint density at `beta_hat`, as in `Model::eval`. Its
        // derivatives with respect to `beta` are zero there, so those with
        // respect to the other parameters are the collapsed density's.
        let n_changepoints = inputs.n_changepoints;
        grad.fill(0.0);
        let mut seg_grad = vec![0.0; n_changepoints + 1];
        let mut seg_grad_t = vec![0.0; n_changepoints + 1];
        let inv_sigma2 = 1.0 / sigma2;
        for c in 0..=n_changepoints {
            let (mut sg, mut sgt) = (0.0, 0.0);
            for i in inputs.segment(c) {
                let d = -self.resid[i] * inv_sigma2 * self.dtrend[i];
                sg += d;
                sgt += d * inputs.t[i];
            }
            seg_grad[c] = sg;
            seg_grad_t[c] = sgt;
        }
        trend_gradient(inputs, &seg, &seg_grad, &seg_grad_t, grad);
        let mut f = (p.k * p.k + p.m * p.m) / 50.0 + 2.0 * sigma2 + prior_beta;
        grad[K] += p.k / 25.0;
        grad[M] += p.m / 25.0;
        for (g, &d) in grad[DELTA..].iter_mut().zip(p.delta) {
            f += d.abs() * inputs.inv_tau;
            *g += sign(d) * inputs.inv_tau;
        }
        let n = inputs.y.len() as f64;
        let jacobian = if inputs.jacobian { 1.0 } else { 0.0 };
        f += n * p.log_sigma + rss / (2.0 * sigma2) - jacobian * p.log_sigma;
        let mut grad_log_sigma = n + 4.0 * sigma2 - rss / sigma2 - jacobian;
        // And log(det(H)) / 2, up to a constant.
        for l in &self.lambda {
            f += 0.5 * (l / sigma2).ln_1p();
            grad_log_sigma -= l / (l + sigma2);
        }
        grad[DELTA + n_changepoints] = grad_log_sigma;

        (f.is_finite() && grad.iter().all(|g| g.is_finite())).then_some(f)
    }

    /// A draw of every parameter: those in `x = [k, m, delta,
    /// log(sigma_obs)]`, and `beta` drawn from its normal given them. The
    /// coefficients of features that are all zero only have their priors, so
    /// are drawn from those.
    fn complete<R: Rng>(&mut self, x: &[f64], rng: &mut R) -> Vec<f64> {
        let p = self.unpack(x);
        let sigma2 = (2.0 * p.log_sigma).exp();
        let (c, _) = self.conditional_mean(&p, sigma2);
        // beta = B z, where z ~ normal(c, sigma^2 / (Lambda + sigma^2)).
        let normal = Normal::standard();
        let z: Vec<f64> = c
            .iter()
            .zip(&self.lambda)
            .map(|(c, l)| c + rng.sample(normal) * (sigma2 / (l + sigma2)).sqrt())
            .collect();
        let mut beta: Vec<f64> = self
            .inputs
            .beta_precision
            .iter()
            .map(|prec| rng.sample(normal) / prec.sqrt())
            .collect();
        for (&k, b) in self.features.iter().zip(self.beta(&z)) {
            beta[k] = b;
        }
        let trend = DELTA + self.inputs.n_changepoints;
        let mut draw = Vec::with_capacity(self.inputs.n_params());
        draw.extend_from_slice(&x[..trend]);
        draw.extend(beta);
        draw.push(x[trend]);
        draw
    }
}

/// Run `run` for each chain, in parallel where there are threads: like
/// CmdStanPy, at most as many at once as there are cores.
#[cfg(not(target_family = "wasm"))]
fn run_chains<T: Send>(chains: u32, run: impl Fn(u32) -> T + Sync) -> Vec<T> {
    use std::sync::{
        atomic::{AtomicU32, Ordering},
        Mutex,
    };
    let workers = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(chains as usize);
    let next = AtomicU32::new(0);
    let results: Vec<Mutex<Option<T>>> = (0..chains).map(|_| Mutex::new(None)).collect();
    // A panic in a chain panics here, once every worker has stopped.
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| loop {
                let chain = next.fetch_add(1, Ordering::Relaxed);
                if chain >= chains {
                    break;
                }
                let result = run(chain);
                *results[chain as usize].lock().expect("not poisoned") = Some(result);
            });
        }
    });
    results
        .into_iter()
        .map(|r| {
            r.into_inner()
                .expect("not poisoned")
                .expect("every chain ran")
        })
        .collect()
}

/// Run `run` for each chain, one after another.
#[cfg(target_family = "wasm")]
fn run_chains<T>(chains: u32, run: impl Fn(u32) -> T) -> Vec<T> {
    (0..chains).map(run).collect()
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
/// The likelihood is evaluated in one of three ways:
///
/// - If the mean is linear in the parameters (a linear or flat trend and no
///   multiplicative features) the residual sum of squares is a quadratic
///   function of them, computed in `O(P^2)` from a QR decomposition of the
///   design matrix, where `P` is the number of parameters. This is the
///   default Prophet configuration.
/// - With a linear or flat trend and multiplicative features, the mean is
///   linear within each trend segment in products of the parameters, so each
///   segment is projected in the same way, if that's cheaper than the next
///   option: see [`PerSegment`].
/// - Otherwise it costs `O(T * K + S)` per evaluation.
#[derive(Debug, Clone)]
struct Model<'a> {
    inputs: Inputs<'a>,
    likelihood: Likelihood,
}

/// The data, and things derived from it which don't change between evaluations.
#[derive(Debug, Clone)]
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
#[derive(Debug, Clone)]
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
    /// Project each trend segment separately, for a linear or flat trend with
    /// multiplicative features: see [`PerSegment`].
    PerSegment(PerSegment),
    /// Compute the mean at every point.
    Direct(Direct),
}

/// The projected likelihood for a linear or flat trend with multiplicative
/// features.
///
/// Within trend segment `c` the mean,
/// `(rate_c * t + offset_c) * (1 + X_m * beta_m) + X_a * beta_a`, is linear in
/// `w_c = [rate_c, rate_c * beta_m, offset_c, offset_c * beta_m, beta_a]`,
/// whose columns are `[t, t * X_m, 1, X_m, X_a]`. So each segment's residual
/// sum of squares can be projected as in [`Likelihood::Projected`], costing
/// `O(q^2)` per evaluation for `q` coefficients rather than `O(n_c * K)` for
/// its `n_c` points. A flat trend is one segment without the `t` columns.
#[derive(Debug, Clone)]
struct PerSegment {
    segments: Vec<Projected>,
    /// The indices in `beta` of the multiplicative and additive features.
    multiplicative: Vec<usize>,
    additive: Vec<usize>,
    /// Scratch space for `w_c`, and for the gradient with respect to it.
    w: Vec<f64>,
    grad_w: Vec<f64>,
    /// Scratch space for the derivatives with respect to each segment's
    /// rate and offset.
    grad_rate: Vec<f64>,
    grad_offset: Vec<f64>,
}

/// Data and scratch space for evaluating the likelihood directly.
///
/// If few of the rows of the features are distinct, as with sub-daily data
/// and daily and weekly seasonality, `X * beta` and its derivatives are only
/// computed at the distinct rows.
#[derive(Debug, Clone)]
struct Direct {
    /// The additive regressors `X[:, k] * s_a[k]` that aren't all zero, as
    /// `(k, column)`, at each distinct row.
    additive: Vec<(usize, Vec<f64>)>,
    /// The multiplicative regressors `X[:, k] * s_m[k]` that aren't all zero,
    /// as `(k, column)`, at each distinct row.
    multiplicative: Vec<(usize, Vec<f64>)>,
    /// The distinct row of each point, unless every row is its own.
    of_row: Option<Vec<u32>>,
    /// Scratch space: `X_sa * beta`, then d(rss / (2 sigma^2))/d(X_sa * beta).
    xa: Vec<f64>,
    /// Scratch space: `X_sm * beta`, then d(rss / (2 sigma^2))/d(X_sm * beta).
    xm: Vec<f64>,
    /// Scratch space for `xa` and `xm` at each distinct row, if `of_row` is set.
    xa_rows: Vec<f64>,
    xm_rows: Vec<f64>,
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

        let additive = feature_columns(data, &data.s_a);
        let multiplicative = feature_columns(data, &data.s_m);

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
            let columns: Vec<&[f64]> = additive
                .iter()
                .chain(&multiplicative)
                .map(|(_, column)| column.as_slice())
                .collect();
            let k = columns.len();
            let per_segment =
                linear.then(|| PerSegment::cost(&inputs, additive.len(), multiplicative.len()));
            // Only look for distinct rows if they could make the direct
            // evaluation cheaper, even than the per-segment projection, and
            // use them if they make it cheaper.
            let best_case = Direct::cost(n, k, Some(1));
            let rows = (best_case < Direct::cost(n, k, None)
                && per_segment.is_none_or(|cost| cost >= best_case))
            .then(|| DistinctRows::new(&columns, n))
            .filter(|rows| Direct::cost(n, k, Some(rows.len())) < Direct::cost(n, k, None));
            let direct = Direct::cost(n, k, rows.as_ref().map(DistinctRows::len));
            match per_segment {
                Some(cost) if cost < direct => {
                    Likelihood::PerSegment(PerSegment::new(&inputs, &additive, &multiplicative))
                }
                _ => Likelihood::Direct(Direct::new(n, additive, multiplicative, rows)),
            }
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
            Likelihood::PerSegment(per_segment) => per_segment.rss(inputs, &p, sigma2, grad),
            Likelihood::Direct(direct) => direct.rss(inputs, &p, sigma2, grad),
        };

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
#[derive(Debug, Clone)]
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

        Self::Projected(Projected::new(d, n, p, inputs.y))
    }
}

impl Projected {
    /// Project `y` onto the columns of the column-major `n x p` matrix `d`,
    /// with a Householder QR decomposition, applying the reflections to `y`
    /// as it goes.
    fn new(mut d: Vec<f64>, n: usize, p: usize, y: &[f64]) -> Self {
        let rows = n.min(p);
        let mut y = y.to_vec();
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
        Self {
            r,
            rows,
            z: y,
            c0,
            resid: vec![0.0; rows],
        }
    }

    /// The Hessian of the negative log density at `x`, row-major, apart
    /// from the changepoints' Laplace priors, whose curvature is zero except
    /// at their kink. Each changepoint gets the precision of its prior
    /// instead, `1 / (2 tau^2)`, so that changepoints the data says little
    /// about keep the scale of their prior.
    fn hessian(&self, inputs: &Inputs<'_>, x: &[f64]) -> Vec<f64> {
        let p = inputs.n_theta();
        let n = p + 1;
        let sigma2 = (2.0 * x[p]).exp();
        let theta = &x[..p];
        let mut h = vec![0.0; n * n];
        // R'R / sigma^2, and the residuals `z - R theta`.
        let mut rss = self.c0;
        let mut rt_resid = vec![0.0; p];
        for i in 0..self.rows {
            let row = &self.r[i * p..(i + 1) * p];
            for a in i..p {
                for b in i..p {
                    h[a * n + b] += row[a] * row[b] / sigma2;
                }
            }
            let resid = self.z[i] - dot_lanes(&row[i..], &theta[i..]);
            rss += resid * resid;
            axpy(resid, &row[i..], &mut rt_resid[i..]);
        }
        // The priors: normal(0, 5) on k and m, normal(0, sigmas) on beta,
        // normal(0, 0.5) on sigma_obs, and the changepoints' stand-in.
        h[K * n + K] += 1.0 / 25.0;
        h[M * n + M] += 1.0 / 25.0;
        for j in 0..inputs.n_changepoints {
            let d = DELTA + j;
            h[d * n + d] += 0.5 * inputs.inv_tau * inputs.inv_tau;
        }
        for (j, prec) in inputs.beta_precision.iter().enumerate() {
            let b = DELTA + inputs.n_changepoints + j;
            h[b * n + b] += prec;
        }
        // log(sigma_obs): d/dlog_sigma of -R'(z - R theta) / sigma^2, and
        // the second derivative of n log_sigma + rss / (2 sigma^2) + 2 sigma^2.
        for a in 0..p {
            let v = 2.0 * rt_resid[a] / sigma2;
            h[a * n + p] = v;
            h[p * n + a] = v;
        }
        h[p * n + p] = 2.0 * rss / sigma2 + 8.0 * sigma2;
        h
    }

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

impl PerSegment {
    fn new(
        inputs: &Inputs<'_>,
        additive: &[(usize, Vec<f64>)],
        multiplicative: &[(usize, Vec<f64>)],
    ) -> Self {
        let linear = inputs.trend_indicator == TrendIndicator::Linear;
        let q = Self::n_coefficients(inputs, additive.len(), multiplicative.len());
        let segments: Vec<_> = Self::ranges(inputs)
            .map(|range| {
                let n = range.len();
                let t = &inputs.t[range.clone()];
                let mut d = Vec::with_capacity(n * q);
                if linear {
                    d.extend_from_slice(t);
                    for (_, x) in multiplicative {
                        d.extend(t.iter().zip(&x[range.clone()]).map(|(t, x)| t * x));
                    }
                }
                d.resize(d.len() + n, 1.0);
                for (_, x) in multiplicative.iter().chain(additive) {
                    d.extend_from_slice(&x[range.clone()]);
                }
                Projected::new(d, n, q, &inputs.y[range])
            })
            .collect();
        Self {
            multiplicative: multiplicative.iter().map(|(k, _)| *k).collect(),
            additive: additive.iter().map(|(k, _)| *k).collect(),
            w: vec![0.0; q],
            grad_w: vec![0.0; q],
            grad_rate: vec![0.0; segments.len()],
            grad_offset: vec![0.0; segments.len()],
            segments,
        }
    }

    /// The number of coefficients in each segment, `w_c`.
    fn n_coefficients(inputs: &Inputs<'_>, n_additive: usize, n_multiplicative: usize) -> usize {
        let trend = if inputs.trend_indicator == TrendIndicator::Linear {
            2
        } else {
            1
        };
        trend * (1 + n_multiplicative) + n_additive
    }

    /// The points in each segment: all of them for a flat trend.
    fn ranges<'a>(inputs: &'a Inputs<'_>) -> impl Iterator<Item = std::ops::Range<usize>> + 'a {
        let linear = inputs.trend_indicator == TrendIndicator::Linear;
        let n_segments = if linear { inputs.n_changepoints + 1 } else { 1 };
        (0..n_segments).map(move |c| {
            if linear {
                inputs.segment(c)
            } else {
                0..inputs.y.len()
            }
        })
    }

    /// The rough cost of an evaluation, to compare with [`Direct::cost`]:
    /// `2 q` for each row of each segment's `R`, plus 400 for each segment.
    /// These costs were fitted to timings of series of 300 to 9,000 points
    /// with 4 to 46 features.
    fn cost(inputs: &Inputs<'_>, n_additive: usize, n_multiplicative: usize) -> usize {
        let q = Self::n_coefficients(inputs, n_additive, n_multiplicative);
        Self::ranges(inputs)
            .map(|r| 2 * q * r.len().min(q) + 400)
            .sum()
    }

    /// The residual sum of squares, adding d(rss / (2 sigma^2))/d(theta) to `grad`.
    // Inlining this into `Model::eval` makes `Direct::rss` there about 20%
    // slower on short series, presumably by changing how LLVM optimizes it.
    #[inline(never)]
    fn rss(&mut self, inputs: &Inputs<'_>, p: &Params<'_>, sigma2: f64, grad: &mut [f64]) -> f64 {
        let linear = inputs.trend_indicator == TrendIndicator::Linear;
        let seg = inputs.segments(p);
        let Self {
            segments,
            multiplicative,
            additive,
            w,
            grad_w,
            grad_rate,
            grad_offset,
        } = self;
        // The rate block is empty for a flat trend.
        let block = 1 + multiplicative.len();
        let rate_block = if linear { block } else { 0 };
        let (grad_trend, grad_beta) = grad.split_at_mut(DELTA + inputs.n_changepoints);
        let mut rss = 0.0;
        for (c, segment) in segments.iter_mut().enumerate() {
            let (rate, offset) = (seg.rate[c], seg.offset[c]);
            let (w_rate, rest) = w.split_at_mut(rate_block);
            let (w_offset, w_additive) = rest.split_at_mut(block);
            lift(rate, p.beta, multiplicative, w_rate);
            lift(offset, p.beta, multiplicative, w_offset);
            for (w, &k) in w_additive.iter_mut().zip(additive.iter()) {
                *w = p.beta[k];
            }
            grad_w.fill(0.0);
            rss += segment.rss(w, sigma2, grad_w);
            let (g_rate, rest) = grad_w.split_at(rate_block);
            let (g_offset, g_additive) = rest.split_at(block);
            grad_rate[c] = unlift(rate, p.beta, multiplicative, g_rate, grad_beta);
            grad_offset[c] = unlift(offset, p.beta, multiplicative, g_offset, grad_beta);
            for (g, &k) in g_additive.iter().zip(additive.iter()) {
                grad_beta[k] += g;
            }
        }
        let (grad_k, rest) = grad_trend.split_first_mut().expect("grad has k");
        let (grad_m, grad_delta) = rest.split_first_mut().expect("grad has m");
        if linear {
            linear_trend_gradient(
                inputs.t_change,
                grad_rate,
                grad_offset,
                grad_k,
                grad_m,
                grad_delta,
            );
        } else {
            *grad_m += grad_offset[0];
        }
        rss
    }
}

/// Write `[s, s * beta[k] for k in multiplicative]` to `w`, unless it's empty.
fn lift(s: f64, beta: &[f64], multiplicative: &[usize], w: &mut [f64]) {
    if let Some((first, rest)) = w.split_first_mut() {
        *first = s;
        for (w, &k) in rest.iter_mut().zip(multiplicative) {
            *w = s * beta[k];
        }
    }
}

/// The derivative with respect to `s` given `grad_w`, the gradient with
/// respect to [`lift`]'s `w`, adding the derivatives with respect to `beta`
/// to `grad_beta`.
fn unlift(
    s: f64,
    beta: &[f64],
    multiplicative: &[usize],
    grad_w: &[f64],
    grad_beta: &mut [f64],
) -> f64 {
    let Some((first, rest)) = grad_w.split_first() else {
        return 0.0;
    };
    let mut grad_s = *first;
    for (g, &k) in rest.iter().zip(multiplicative) {
        grad_s += beta[k] * g;
        grad_beta[k] += s * g;
    }
    grad_s
}

/// Back-propagate the derivatives with respect to each segment's rate and
/// offset of a linear trend to `k`, `m` and the changepoints.
fn linear_trend_gradient(
    t_change: &[f64],
    grad_rate: &[f64],
    grad_offset: &[f64],
    grad_k: &mut f64,
    grad_m: &mut f64,
    grad_delta: &mut [f64],
) {
    let (mut rate_adj, mut offset_adj) = (0.0, 0.0);
    for c in (0..grad_rate.len()).rev() {
        rate_adj += grad_rate[c];
        offset_adj += grad_offset[c];
        if c > 0 {
            grad_delta[c - 1] += rate_adj - t_change[c - 1] * offset_adj;
        }
    }
    *grad_k += rate_adj;
    *grad_m += offset_adj;
}

impl Direct {
    /// Evaluate with the columns `additive` and `multiplicative` of the `n`
    /// points, at only the distinct `rows` if given.
    fn new(
        n: usize,
        additive: Vec<(usize, Vec<f64>)>,
        multiplicative: Vec<(usize, Vec<f64>)>,
        rows: Option<DistinctRows>,
    ) -> Self {
        let Some(rows) = rows else {
            return Self {
                additive,
                multiplicative,
                of_row: None,
                xa: vec![0.0; n],
                xm: vec![0.0; n],
                xa_rows: vec![],
                xm_rows: vec![],
            };
        };
        let at_rows = |columns: Vec<(usize, Vec<f64>)>| {
            columns
                .into_iter()
                .map(|(k, column)| (k, rows.first.iter().map(|&i| column[i]).collect()))
                .collect()
        };
        Self {
            additive: at_rows(additive),
            multiplicative: at_rows(multiplicative),
            xa: vec![0.0; n],
            xm: vec![0.0; n],
            xa_rows: vec![0.0; rows.len()],
            xm_rows: vec![0.0; rows.len()],
            of_row: Some(rows.of_row),
        }
    }

    /// The rough cost of an evaluation, to compare with [`PerSegment::cost`]:
    /// `2 K + 10` for each point, or with `n_rows` distinct rows, 20 for each
    /// point and `2 K` for each distinct row. These costs were fitted to
    /// timings of series of 300 to 26,000 points with 4 to 14 features.
    fn cost(n: usize, n_features: usize, n_rows: Option<usize>) -> usize {
        match n_rows {
            Some(n_rows) => 20 * n + 2 * n_features * n_rows,
            None => n * (2 * n_features + 10),
        }
    }

    /// Compute the residual sum of squares directly, adding
    /// d(rss / (2 sigma^2))/d(theta) to `grad`.
    fn rss(&mut self, inputs: &Inputs<'_>, p: &Params<'_>, sigma2: f64, grad: &mut [f64]) -> f64 {
        let t = inputs.t;
        let (trend_indicator, n_changepoints) = (inputs.trend_indicator, inputs.n_changepoints);
        let Self {
            additive,
            multiplicative,
            of_row,
            xa,
            xm,
            xa_rows,
            xm_rows,
        } = self;
        // `X * beta` at each distinct row, then at each point.
        let (xa_at, xm_at) = match of_row {
            Some(_) => (&mut *xa_rows, &mut *xm_rows),
            None => (&mut *xa, &mut *xm),
        };
        xa_at.fill(0.0);
        for (k, col) in additive.iter() {
            axpy(p.beta[*k], col, xa_at);
        }
        xm_at.fill(0.0);
        for (k, col) in multiplicative.iter() {
            axpy(p.beta[*k], col, xm_at);
        }
        if let Some(of_row) = of_row {
            for ((xa, xm), &r) in xa.iter_mut().zip(xm.iter_mut()).zip(&*of_row) {
                *xa = xa_rows[r as usize];
                *xm = xm_rows[r as usize];
            }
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

        // Sum the derivatives over each distinct row's points.
        let (xa_at, xm_at) = match of_row {
            Some(of_row) => {
                xa_rows.fill(0.0);
                xm_rows.fill(0.0);
                for ((xa, xm), &r) in xa.iter().zip(xm.iter()).zip(&*of_row) {
                    xa_rows[r as usize] += xa;
                    xm_rows[r as usize] += xm;
                }
                (&*xa_rows, &*xm_rows)
            }
            None => (&*xa, &*xm),
        };
        let grad_beta = &mut grad[DELTA + n_changepoints..];
        for (k, col) in additive.iter() {
            grad_beta[*k] += dot_lanes(col, xa_at);
        }
        for (k, col) in multiplicative.iter() {
            grad_beta[*k] += dot_lanes(col, xm_at);
        }

        trend_gradient(inputs, &seg, &seg_grad, &seg_grad_t, grad);
        rss
    }
}

/// Back-propagate the derivatives of the objective with respect to the
/// trend's linear predictor (for a logistic trend, the argument of the
/// inverse logit), summed over each segment's points (`seg_grad`) and
/// weighted by each point's `t` (`seg_grad_t`), to `k`, `m` and the
/// changepoints, adding them to `grad`.
fn trend_gradient(
    inputs: &Inputs<'_>,
    seg: &Segments,
    seg_grad: &[f64],
    seg_grad_t: &[f64],
    grad: &mut [f64],
) {
    let (t_change, n_changepoints) = (inputs.t_change, inputs.n_changepoints);
    let (grad_k, rest) = grad
        .split_first_mut()
        .expect("grad has at least 3 elements");
    let (grad_m, rest) = rest
        .split_first_mut()
        .expect("grad has at least 3 elements");
    let grad_delta = &mut rest[..n_changepoints];
    match inputs.trend_indicator {
        TrendIndicator::Flat => *grad_m += seg_grad.iter().sum::<f64>(),
        TrendIndicator::Linear => {
            linear_trend_gradient(t_change, seg_grad_t, seg_grad, grad_k, grad_m, grad_delta);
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
    /// Whether to optimize the changepoints' rate adjustments as [`Split`]
    /// does. Only `NativeOptimizer::optimize` reads this.
    split_delta: bool,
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
            split_delta: opts.split_delta.unwrap_or(false),
            init_alpha: opts.init_alpha.unwrap_or(1e-3),
            tol_obj: opts.tol_obj.unwrap_or(1e-12),
            tol_rel_obj: opts.tol_rel_obj.unwrap_or(1e4),
            tol_grad: opts.tol_grad.unwrap_or(1e-8),
            tol_rel_grad: opts.tol_rel_grad.unwrap_or(1e7),
            tol_param: opts.tol_param.unwrap_or(1e-8),
            max_iter: opts.iter.unwrap_or(2000) as usize,
        }
    }

    /// The settings for fitting `data`: as [`Settings::new`], except that for
    /// a logistic trend with at least 10,000 points, L-BFGS keeps 40 updates
    /// rather than Stan's 5 and splits the changepoints' rate adjustments as
    /// [`Split`] does, unless `opts` says otherwise.
    ///
    /// Such fits are badly conditioned: the curvature along the seasonality
    /// coefficients and the trend's offset grows with the number of points,
    /// while some combinations of the changepoint rates are nearly flat. Five
    /// updates cannot capture that, so L-BFGS crawls, often until the
    /// iteration limit, well short of the optimum. With 40 it takes about a
    /// fifth of the evaluations and gets closer. Splitting the rate
    /// adjustments saves more evaluations still, and rescues the rare fits
    /// that stop at the kink in their prior far short of the optimum.
    ///
    /// Elsewhere neither pays. The other trends evaluate quickly, as do
    /// shorter series, so the longer history's bookkeeping costs more than
    /// the iterations it saves, and on short histories the closer optimum
    /// that either finds tends to forecast worse.
    fn for_data(opts: &OptimizeOpts, data: &Data) -> Self {
        let mut settings = Self::new(opts);
        if data.trend_indicator == TrendIndicator::Logistic && data.T >= 10_000 {
            settings.history_size = opts.history_size.map_or(40, |h| h as usize);
            settings.split_delta = opts.split_delta.unwrap_or(true);
        }
        settings
    }
}

/// Where a changepoint's rate adjustment starts at 0, the value both of
/// [`Split`]'s parameters for it start at, rather than 0 itself, where their
/// gradient is 0, so L-BFGS would never move them.
const SPLIT_START: f64 = 0.1;

/// The changepoints' rate adjustments `delta` as `u² - v²`, with the term
/// `|delta| / tau` of their Laplace prior in the objective replaced by
/// `(u² + v²) / tau`.
///
/// That term has a kink at 0, where many of the adjustments sit at the
/// optimum. L-BFGS assumes a smooth objective, so it estimates the curvature
/// poorly near the kink, and on long logistic fits it sometimes stops, on its
/// test of the relative gradient, far short of the optimum, as Stan's does.
/// The replacement is smooth, with the same optimum: for a given `delta`,
/// `u² + v²` is smallest, at `|delta|`, where one of `u` and `v` is 0.
///
/// It wraps an objective with parameters `[k, m, delta[0..s], ..]`, and has
/// parameters `[k, m, u[0..s], v[0..s], ..]`.
struct Split {
    /// The number of changepoints.
    s: usize,
    /// `1 / tau`.
    inv_tau: f64,
}

impl Split {
    fn new(inputs: &Inputs<'_>) -> Self {
        Self {
            s: inputs.n_changepoints,
            inv_tau: inputs.inv_tau,
        }
    }

    /// Minimize `func`, an objective of the original parameters, with L-BFGS
    /// over the split ones, from `x0`. Returns the original parameters.
    fn minimize<F>(&self, func: &mut F, x0: &[f64], settings: &Settings) -> Result<Vec<f64>, Error>
    where
        F: FnMut(&[f64], &mut [f64]) -> Option<f64>,
    {
        let (mut x, mut g) = (Vec::new(), Vec::new());
        let mut split = |xs: &[f64], gs: &mut [f64]| self.eval(func, xs, gs, &mut x, &mut g);
        let xs = minimize(&mut split, self.lift(x0, SPLIT_START), settings)?;
        self.lower_into(&xs, &mut x);
        Ok(x)
    }

    /// The split parameters at the original ones, `x`, with `u` and `v` both
    /// `c` where `delta` is 0.
    fn lift(&self, x: &[f64], c: f64) -> Vec<f64> {
        let (head, rest) = x.split_at(DELTA);
        let (delta, tail) = rest.split_at(self.s);
        let mut xs = Vec::with_capacity(x.len() + self.s);
        xs.extend_from_slice(head);
        xs.extend(
            delta
                .iter()
                .map(|&d| if d >= 0.0 { (d + c * c).sqrt() } else { c }),
        );
        xs.extend(
            delta
                .iter()
                .map(|&d| if d >= 0.0 { c } else { (c * c - d).sqrt() }),
        );
        xs.extend_from_slice(tail);
        xs
    }

    /// Write the original parameters at the split ones, `xs`, into `x`.
    fn lower_into(&self, xs: &[f64], x: &mut Vec<f64>) {
        let (head, rest) = xs.split_at(DELTA);
        let (u, rest) = rest.split_at(self.s);
        let (v, tail) = rest.split_at(self.s);
        x.clear();
        x.extend_from_slice(head);
        x.extend(u.iter().zip(v).map(|(u, v)| u * u - v * v));
        x.extend_from_slice(tail);
    }

    /// The split objective at `xs`, from `func`, the objective of the
    /// original parameters, writing its gradient into `gs`. `x` and `g` are
    /// scratch space.
    fn eval<F>(
        &self,
        func: &mut F,
        xs: &[f64],
        gs: &mut [f64],
        x: &mut Vec<f64>,
        g: &mut Vec<f64>,
    ) -> Option<f64>
    where
        F: FnMut(&[f64], &mut [f64]) -> Option<f64>,
    {
        self.lower_into(xs, x);
        g.clear();
        g.resize(x.len(), 0.0);
        let mut f = func(x, g)?;
        let s = self.s;
        let (u, v) = xs[DELTA..DELTA + 2 * s].split_at(s);
        gs[..DELTA].copy_from_slice(&g[..DELTA]);
        for j in 0..s {
            let d = x[DELTA + j];
            f += (u[j] * u[j] + v[j] * v[j] - d.abs()) * self.inv_tau;
            // The derivative with respect to `delta` without the prior's term.
            let smooth = g[DELTA + j] - sign(d) * self.inv_tau;
            gs[DELTA + j] = 2.0 * u[j] * (smooth + self.inv_tau);
            gs[DELTA + s + j] = 2.0 * v[j] * (self.inv_tau - smooth);
        }
        gs[DELTA + 2 * s..].copy_from_slice(&g[DELTA + s..]);
        (f.is_finite() && gs.iter().all(|g| g.is_finite())).then_some(f)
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
    use augurs_testing::{assert_all_close, assert_approx_eq};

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
        data_with_len(trend_indicator, multiplicative, 60)
    }

    fn data_with_len(trend_indicator: TrendIndicator, multiplicative: bool, n: usize) -> Data {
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

    /// Logistic fits with at least 10,000 points keep a longer history and
    /// split `delta`, unless the options say otherwise.
    #[test]
    fn long_logistic_fit_settings() {
        let settings = |trend, n, opts: &OptimizeOpts| {
            let settings = Settings::for_data(opts, &data_with_len(trend, false, n));
            (settings.history_size, settings.split_delta)
        };
        let defaults = OptimizeOpts::default();
        assert_eq!(
            settings(TrendIndicator::Logistic, 10_000, &defaults),
            (40, true)
        );
        assert_eq!(
            settings(TrendIndicator::Logistic, 9_999, &defaults),
            (5, false)
        );
        assert_eq!(
            settings(TrendIndicator::Linear, 10_000, &defaults),
            (5, false)
        );
        let explicit = OptimizeOpts::default()
            .with_history_size(7)
            .with_split_delta(false);
        assert_eq!(
            settings(TrendIndicator::Logistic, 10_000, &explicit),
            (7, false)
        );
        let split = OptimizeOpts::default().with_split_delta(true);
        assert_eq!(settings(TrendIndicator::Linear, 60, &split), (5, true));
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

    #[test]
    fn hessian_matches_finite_differences() {
        for trend in [TrendIndicator::Linear, TrendIndicator::Flat] {
            let data = data(trend, false);
            let mut model = Model::new(&data, true).unwrap();
            let Likelihood::Projected(projected) = &model.likelihood else {
                panic!("{trend:?} should be projected");
            };
            let hessian = projected.hessian(&model.inputs, &X);
            let n = X.len();
            let (mut lo, mut hi) = (vec![0.0; n], vec![0.0; n]);
            for j in 0..n {
                let h = 1e-6;
                let (mut x_lo, mut x_hi) = (X.to_vec(), X.to_vec());
                x_lo[j] -= h;
                x_hi[j] += h;
                model.eval(&x_lo, &mut lo).unwrap();
                model.eval(&x_hi, &mut hi).unwrap();
                for i in 0..n {
                    let mut fd = (hi[i] - lo[i]) / (2.0 * h);
                    // The changepoints' prior precision stands in for the
                    // Laplace prior's curvature, which is zero away from 0.
                    if i == j && (DELTA..DELTA + 3).contains(&i) {
                        fd += 0.5 / (0.05 * 0.05);
                    }
                    let actual = hessian[i * n + j];
                    assert!(
                        (fd - actual).abs() <= 1e-4 * fd.abs().max(1.0),
                        "{trend:?}, ({i}, {j}): analytic {actual} vs numeric {fd}",
                    );
                }
            }
        }
    }

    #[test]
    fn whitened_gradient_matches_finite_differences() {
        let linear = data(TrendIndicator::Linear, false);
        let mut model = Model::new(&linear, true).unwrap();
        let whitening = Whitening::new(&model, &X).unwrap();
        let mut theta = vec![0.0; X.len()];
        let mut potential = |phi: &[f64], g: &mut [f64]| {
            whitening.theta(phi, &mut theta);
            let f = model.eval(&theta, g).unwrap();
            whitening.gradient(g);
            f
        };
        let phi = whitening.phi(&X);
        let mut back = vec![0.0; X.len()];
        whitening.theta(&phi, &mut back);
        assert_all_close(&back, &X);
        let mut grad = vec![0.0; X.len()];
        potential(&phi, &mut grad);
        let mut scratch = vec![0.0; X.len()];
        for i in 0..X.len() {
            let h = 1e-6;
            let (mut lo, mut hi) = (phi.clone(), phi.clone());
            lo[i] -= h;
            hi[i] += h;
            let fd = (potential(&hi, &mut scratch) - potential(&lo, &mut scratch)) / (2.0 * h);
            assert!(
                (fd - grad[i]).abs() <= 1e-5 * fd.abs().max(1.0),
                "param {i}: analytic {} vs numeric {fd}",
                grad[i],
            );
        }
        // Only projected likelihoods are whitened.
        let logistic = data(TrendIndicator::Logistic, false);
        assert!(Whitening::new(&Model::new(&logistic, true).unwrap(), &X).is_none());
    }

    /// `beta`'s conditional precision `H` and mean `beta_hat` at the
    /// parameters `x` (with any `beta`), computed directly from the data.
    fn conditional_beta(
        data: &Data,
        model: &Model<'_>,
        x: &[f64],
    ) -> (nalgebra::DMatrix<f64>, nalgebra::DVector<f64>) {
        let inputs = &model.inputs;
        let p = inputs.unpack(x);
        let sigma2 = (2.0 * p.log_sigma).exp();
        let (n, k) = (inputs.y.len(), inputs.n_regressors);
        let xa =
            nalgebra::DMatrix::from_fn(n, k, |i, j| data.X[i * k + j] * f64::from(data.s_a[j]));
        let resid = nalgebra::DVector::from_iterator(
            n,
            inputs.y.iter().zip(inputs.trend(&p)).map(|(y, t)| y - t),
        );
        let h = xa.transpose() * &xa / sigma2
            + nalgebra::DMatrix::from_diagonal(&nalgebra::DVector::from_column_slice(
                &inputs.beta_precision,
            ));
        let beta_hat = h
            .clone()
            .cholesky()
            .unwrap()
            .solve(&(xa.transpose() * resid / sigma2));
        (h, beta_hat)
    }

    /// The collapsed density is the joint density at `beta`'s conditional
    /// mean, divided by the square root of the determinant of its
    /// conditional precision, up to a constant.
    #[test]
    fn collapsed_density_integrates_out_beta() {
        // Only a logistic trend with only additive features is collapsed.
        for (trend, multiplicative) in [
            (TrendIndicator::Logistic, true),
            (TrendIndicator::Linear, false),
        ] {
            let data = data(trend, multiplicative);
            assert!(Collapsed::new(&data, &Model::new(&data, true).unwrap()).is_none());
        }
        // Nor one whose features aren't finite, or whose QR decomposition
        // overflows.
        for x in [f64::INFINITY, 1e200] {
            let mut infinite = data(TrendIndicator::Logistic, false);
            infinite.X[0] = x;
            assert!(Collapsed::new(&infinite, &Model::new(&infinite, true).unwrap()).is_none());
        }

        let data = data(TrendIndicator::Logistic, false);
        let mut model = Model::new(&data, true).unwrap();
        let mut collapsed = Collapsed::new(&data, &model).unwrap();
        let log_det_prior: f64 = model.inputs.beta_precision.iter().map(|p| p.ln()).sum();
        let mut joint = X.to_vec();
        for log_sigma in [-1.5, 0.5] {
            joint[9] = log_sigma;
            let x = [&joint[..5], &joint[9..]].concat();
            let (h, beta_hat) = conditional_beta(&data, &model, &joint);
            joint[5..9].copy_from_slice(beta_hat.as_slice());
            let mut joint_grad = vec![0.0; joint.len()];
            let f_joint = model.eval(&joint, &mut joint_grad).unwrap();
            // `beta_hat` maximizes the joint density.
            assert_all_close(&joint_grad[5..9], &[0.0; 4]);
            let mut grad = vec![0.0; x.len()];
            let f = collapsed.eval(&x, &mut grad).unwrap();
            let log_det = 2.0 * h.cholesky().unwrap().l().diagonal().map(f64::ln).sum();
            assert_approx_eq!(f, f_joint + 0.5 * (log_det - log_det_prior), 1e-9);

            let mut scratch = vec![0.0; x.len()];
            for i in 0..x.len() {
                let step = 1e-6;
                let (mut lo, mut hi) = (x.clone(), x.clone());
                lo[i] -= step;
                hi[i] += step;
                let fd = (collapsed.eval(&hi, &mut scratch).unwrap()
                    - collapsed.eval(&lo, &mut scratch).unwrap())
                    / (2.0 * step);
                assert!(
                    (fd - grad[i]).abs() <= 1e-5 * fd.abs().max(1.0),
                    "log_sigma = {log_sigma}, param {i}: analytic {} vs numeric {fd}",
                    grad[i],
                );
            }
        }
    }

    /// Draws of `beta` given the other parameters have its conditional mean
    /// and covariance, and the coefficients of features that are all zero
    /// are drawn from their priors.
    #[test]
    fn collapsed_draws_beta_from_its_conditional() {
        let mut data = data(TrendIndicator::Logistic, false);
        for row in data.X.as_chunks_mut::<4>().0 {
            row[2] = 0.0;
        }
        let model = Model::new(&data, true).unwrap();
        let mut collapsed = Collapsed::new(&data, &model).unwrap();
        let x = [&X[..5], &X[9..]].concat();
        let (h, beta_hat) = conditional_beta(&data, &model, &X);
        // Whiten the draws of the other coefficients by `H`, so they should
        // be independent standard normals; and scale the third's by its prior.
        let active = [0, 1, 3];
        let h = h.select_rows(&active).select_columns(&active);
        let l = h.cholesky().unwrap().l();
        let mut rng = StdRng::seed_from_u64(1);
        let n_draws = 4000;
        let mut z = nalgebra::DMatrix::zeros(4, n_draws);
        for d in 0..n_draws {
            let draw = collapsed.complete(&x, &mut rng);
            assert_eq!([&draw[..5], &draw[9..]].concat(), x);
            let diff = nalgebra::DVector::from_iterator(
                3,
                active.iter().map(|&k| draw[5 + k] - beta_hat[k]),
            );
            z.view_mut((0, d), (3, 1))
                .copy_from(&(l.transpose() * diff));
            z[(3, d)] = draw[7] / 0.5;
        }
        let mean = z.column_mean();
        let centered = &z - &mean * nalgebra::RowDVector::from_element(n_draws, 1.0);
        let cov = &centered * centered.transpose() / (n_draws - 1) as f64;
        // About 5 standard errors.
        for i in 0..4 {
            assert!(mean[i].abs() < 0.08, "mean {i}: {}", mean[i]);
            for j in 0..4 {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (cov[(i, j)] - expected).abs() < 0.1,
                    "cov {i}, {j}: {}",
                    cov[(i, j)]
                );
            }
        }
    }

    /// Prophet's initial `k` and `m` come from the first and last
    /// observations, which here the daily seasonality puts below 1% of the
    /// cap, so they're 0.05 and 94, far from the trend's 6 and 0.5: chains
    /// starting there don't reach it during warmup. Fitting `k` and `m` with
    /// the rate adjustments held at zero finds it, and so do all the chains.
    #[test]
    fn sample_finds_logistic_trend_far_from_init() {
        let (n, n_changepoints) = (240, 25);
        let t: Vec<f64> = (0..n).map(|i| i as f64 / (n - 1) as f64).collect();
        let x: Vec<f64> = (0..n)
            .flat_map(|i| {
                let a = 2.0 * std::f64::consts::PI * i as f64 / 24.0;
                [a.sin(), a.cos(), (2.0 * a).sin(), (2.0 * a).cos()]
            })
            .collect();
        let y = t
            .iter()
            .zip(noise(n, 3))
            .enumerate()
            .map(|(i, (t, e))| inv_logit(6.0 * (t - 0.5)) - 2.0 * x[4 * i + 1] + 0.05 * e)
            .collect();
        let data = Data {
            T: n as i32,
            y,
            t,
            cap: vec![1.0; n],
            S: n_changepoints as i32,
            t_change: (1..=n_changepoints)
                .map(|j| 0.8 * j as f64 / (n_changepoints + 1) as f64)
                .collect(),
            trend_indicator: TrendIndicator::Logistic,
            K: 4,
            s_a: vec![1; 4],
            s_m: vec![0; 4],
            X: x,
            sigmas: vec![pf(10.0); 4],
            tau: pf(0.05),
        };
        // Prophet's `logistic_growth_init` with both observations at 1% of
        // the cap: it raises the first ratio by 5% to separate them.
        let (l0, l1) = (104.0_f64.ln(), 99.0_f64.ln());
        let init = InitialParams {
            k: l0 - l1,
            m: l0 / (l0 - l1),
            delta: vec![0.0; n_changepoints],
            beta: vec![0.0; 4],
            sigma_obs: pf(1.0),
        };
        let model = Model::new(&data, true).unwrap();
        let x0 = initial_point(&init, &model.inputs).unwrap();
        let start = Collapsed::new(&data, &model).unwrap().start(&x0);
        assert!(
            (start[K] - 6.0).abs() < 0.2 && (start[M] - 0.5).abs() < 0.05,
            "started at k = {}, m = {}",
            start[K],
            start[M]
        );

        let opts = SampleOpts {
            warmup: Some(150),
            samples: Some(100),
            seed: Some(1),
            ..Default::default()
        };
        let draws = NativeOptimizer::new().sample(&init, &data, &opts).unwrap();
        for (chain, k) in draws.k.chunks(100).enumerate() {
            let mean = k.iter().sum::<f64>() / 100.0;
            assert!((mean - 6.0).abs() < 0.5, "chain {chain}'s mean k is {mean}");
        }

        // Started from `init`, none of the chains finds it.
        let opts = opts.with_disperse_starts(false);
        let draws = NativeOptimizer::new().sample(&init, &data, &opts).unwrap();
        for (chain, k) in draws.k.chunks(100).enumerate() {
            let mean = k.iter().sum::<f64>() / 100.0;
            assert!((mean - 6.0).abs() > 1.0, "chain {chain}'s mean k is {mean}");
        }
    }

    /// `X W` is decomposed without forming `W X'X W`, whose entries here all
    /// round to `2^57`, as for two equal columns. The data identify the
    /// difference of the coefficients, though: given `sigma_obs = 1 / 16`, the
    /// conditional variance of `(beta_1 - beta_2) / sqrt(2)` is `1 / 257`
    /// rather than its prior's 1.
    #[test]
    fn collapsed_resolves_poorly_conditioned_designs() {
        let big = 2.0_f64.powi(28);
        let data = Data {
            T: 2,
            y: vec![0.5; 2],
            t: vec![0.0, 1.0],
            cap: vec![1.0; 2],
            S: 1,
            t_change: vec![0.5],
            trend_indicator: TrendIndicator::Logistic,
            K: 2,
            s_a: vec![1; 2],
            s_m: vec![0; 2],
            X: vec![big, big + 1.0, big, big - 1.0],
            sigmas: vec![pf(1.0); 2],
            tau: pf(0.05),
        };
        let collapsed = Collapsed::new(&data, &Model::new(&data, true).unwrap()).unwrap();
        // `u' B diag(sigma^2 / (lambda + sigma^2)) B' u`.
        let sigma2 = 1.0 / 256.0;
        let variance: f64 = (0..2)
            .map(|j| {
                let ub = (collapsed.b[2 * j] - collapsed.b[2 * j + 1]) / 2.0_f64.sqrt();
                ub * ub * sigma2 / (collapsed.lambda[j] + sigma2)
            })
            .sum();
        assert!((variance * 257.0 - 1.0).abs() < 1e-6, "{variance}");
    }

    /// With two equal columns, `(beta_1 - beta_2) / sqrt(2)` is standard
    /// normal given every other parameter: the data can't tell the two
    /// coefficients apart, so only the prior speaks to their difference.
    /// That has to hold whatever the columns' scale, even with a small
    /// `sigma_obs`, which amplifies rounding along that direction.
    #[test]
    fn collapsed_keeps_the_prior_on_unidentified_directions() {
        for (scale, shape) in [(1.0, [1.0; 3]), (1e12, [1.0; 3]), (1e12, [0.3, -1.1, 0.7])] {
            let x: Vec<f64> = shape.iter().flat_map(|v| [v * scale; 2]).collect();
            let data = Data {
                T: 3,
                y: vec![1.0; 3],
                t: vec![0.0, 0.5, 1.0],
                cap: vec![1.0; 3],
                S: 1,
                t_change: vec![0.5],
                trend_indicator: TrendIndicator::Logistic,
                K: 2,
                s_a: vec![1; 2],
                s_m: vec![0; 2],
                X: x,
                sigmas: vec![pf(1.0); 2],
                tau: pf(0.05),
            };
            let model = Model::new(&data, true).unwrap();
            let mut collapsed = Collapsed::new(&data, &model).unwrap();
            // k, m, delta and log(sigma_obs).
            let point = [1.0, 0.5, 0.0, 1e-4_f64.ln()];
            let mut rng = StdRng::seed_from_u64(1);
            let n_draws = 2000;
            let z: Vec<f64> = (0..n_draws)
                .map(|_| {
                    let draw = collapsed.complete(&point, &mut rng);
                    (draw[3] - draw[4]) / 2.0_f64.sqrt()
                })
                .collect();
            let mean = z.iter().sum::<f64>() / n_draws as f64;
            let sd =
                (z.iter().map(|z| (z - mean).powi(2)).sum::<f64>() / (n_draws - 1) as f64).sqrt();
            // About 5 standard errors.
            assert!(
                mean.abs() < 0.12,
                "scale {scale}, shape {shape:?}: mean {mean}"
            );
            assert!(
                (sd - 1.0).abs() < 0.08,
                "scale {scale}, shape {shape:?}: sd {sd}"
            );
        }
    }

    /// With more parameters than the sampler sets up dense matrices for, it
    /// neither whitens the model nor integrates out `beta`.
    #[test]
    fn no_dense_matrices_for_many_parameters() {
        let k = MAX_DENSE + 1;
        for trend in [TrendIndicator::Linear, TrendIndicator::Logistic] {
            let mut data = data(trend, false);
            let n = data.y.len();
            data.K = k as i32;
            data.s_a = vec![1; k];
            data.s_m = vec![0; k];
            data.X = noise(n * k, 2);
            data.sigmas = vec![pf(1.0); k];
            let model = Model::new(&data, true).unwrap();
            let x0 = vec![0.0; model.inputs.n_params()];
            assert!(Whitening::new(&model, &x0).is_none());
            assert!(Collapsed::new(&data, &model).is_none());
        }
    }

    #[test]
    fn per_segment_is_used_for_long_segments() {
        let uses_per_segment = |trend, n| {
            let data = data_with_len(trend, true, n);
            let model = Model::new(&data, false).unwrap();
            matches!(model.likelihood, Likelihood::PerSegment(_))
        };
        for trend in [TrendIndicator::Linear, TrendIndicator::Flat] {
            assert!(!uses_per_segment(trend, 20), "{trend:?}");
            assert!(uses_per_segment(trend, 3000), "{trend:?}");
        }
        assert!(!uses_per_segment(TrendIndicator::Logistic, 3000));
    }

    #[test]
    fn direct_matches_at_distinct_rows() {
        for trend in [
            TrendIndicator::Linear,
            TrendIndicator::Logistic,
            TrendIndicator::Flat,
        ] {
            // Repeat the first 6 rows of the features.
            let mut data = data(trend, true);
            let first = data.X[..6 * 4].to_vec();
            for (i, row) in data.X.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                row.copy_from_slice(&first[(i % 6) * 4..][..4]);
            }
            let n = data.y.len();
            let (add, mult) = (
                feature_columns(&data, &data.s_a),
                feature_columns(&data, &data.s_m),
            );
            let columns: Vec<&[f64]> = add.iter().chain(&mult).map(|(_, c)| c.as_slice()).collect();
            let rows = DistinctRows::new(&columns, n);
            assert_eq!(rows.len(), 6);
            let mut model = Model::new(&data, true).unwrap();
            let all = Direct::new(n, add.clone(), mult.clone(), None);
            let distinct = Direct::new(n, add, mult, Some(rows));
            model.likelihood = Likelihood::Direct(all);
            let mut expected = vec![0.0; X.len()];
            let f_expected = model.eval(&X, &mut expected).unwrap();
            model.likelihood = Likelihood::Direct(distinct);
            let mut actual = vec![0.0; X.len()];
            let f_actual = model.eval(&X, &mut actual).unwrap();
            // Only the derivatives with respect to `beta` are summed in a
            // different order.
            assert_eq!(f_actual.to_bits(), f_expected.to_bits(), "{trend:?}");
            for (a, e) in actual.iter().zip(&expected) {
                assert!(
                    (a - e).abs() < 1e-12 * e.abs().max(1.0),
                    "{trend:?}: {actual:?} vs {expected:?}"
                );
            }
        }
    }

    #[test]
    fn per_segment_matches_direct() {
        for (trend, additive, short_segments) in [
            (TrendIndicator::Linear, false, false),
            (TrendIndicator::Linear, true, false),
            (TrendIndicator::Linear, true, true),
            (TrendIndicator::Flat, false, false),
            (TrendIndicator::Flat, true, false),
        ] {
            let mut data = data(trend, true);
            if !additive {
                data.s_a = vec![0; 4];
                data.s_m = vec![1; 4];
            }
            if short_segments {
                // Segments of 12, 1, 0 and 47 points, so two have fewer
                // points than coefficients.
                data.t_change = vec![0.2, 0.205, 0.21];
            }
            let n = data.y.len();
            let (add, mult) = (
                feature_columns(&data, &data.s_a),
                feature_columns(&data, &data.s_m),
            );
            let mut model = Model::new(&data, true).unwrap();
            let per_segment = PerSegment::new(&model.inputs, &add, &mult);
            let direct = Direct::new(n, add, mult, None);
            let mut x = X.to_vec();
            for _ in 0..2 {
                model.likelihood = Likelihood::Direct(direct.clone());
                let mut expected = vec![0.0; x.len()];
                let f_expected = model.eval(&x, &mut expected).unwrap();
                model.likelihood = Likelihood::PerSegment(per_segment.clone());
                let mut actual = vec![0.0; x.len()];
                let f_actual = model.eval(&x, &mut actual).unwrap();
                let msg = format!("{trend:?}, additive={additive}, short={short_segments}");
                assert!(
                    (f_actual - f_expected).abs() < 1e-9 * f_expected.abs(),
                    "{msg}: {f_actual} vs {f_expected}"
                );
                for (a, e) in actual.iter().zip(&expected) {
                    assert!(
                        (a - e).abs() < 1e-8 * e.abs().max(1.0),
                        "{msg}: {actual:?} vs {expected:?}"
                    );
                }
                // And at a point with larger, negative effects.
                x.iter_mut().for_each(|x| *x *= -2.0);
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

    /// The split objective is the original one where one of each `u` and
    /// `v` is 0, and its gradient is right everywhere.
    #[test]
    fn split_matches_original() {
        let data = data(TrendIndicator::Logistic, false);
        let mut model = Model::new(&data, false).unwrap();
        let split = Split::new(&model.inputs);
        let s = split.s;
        let mut func = |x: &[f64], g: &mut [f64]| model.eval(x, g);
        let (mut x, mut g) = (Vec::new(), Vec::new());
        let n = X.len() + s;
        let mut grad = vec![0.0; n];
        let xs = split.lift(&X, 0.0);
        let f = split
            .eval(&mut func, &xs, &mut grad, &mut x, &mut g)
            .unwrap();
        let mut orig = vec![0.0; X.len()];
        assert_approx_eq!(f, func(&X, &mut orig).unwrap(), 1e-9);
        split.lower_into(&xs, &mut x);
        assert!(x.iter().zip(X).all(|(a, b)| (a - b).abs() < 1e-12), "{x:?}");

        let xs = split.lift(&X, 0.3);
        split
            .eval(&mut func, &xs, &mut grad, &mut x, &mut g)
            .unwrap();
        let mut scratch = vec![0.0; n];
        for i in 0..n {
            let h = 1e-6;
            let (mut lo, mut hi) = (xs.clone(), xs.clone());
            lo[i] -= h;
            hi[i] += h;
            let mut eval = |p: &[f64]| {
                split
                    .eval(&mut func, p, &mut scratch, &mut x, &mut g)
                    .unwrap()
            };
            let fd = (eval(&hi) - eval(&lo)) / (2.0 * h);
            assert!(
                (fd - grad[i]).abs() <= 1e-5 * fd.abs().max(1.0),
                "param {i}: analytic {} vs numeric {fd}",
                grad[i]
            );
        }
    }

    /// L-BFGS over the split parameters should reach an optimum about as good
    /// as L-BFGS over the original ones.
    #[test]
    fn split_minimize_matches_lbfgs() {
        for trend in [TrendIndicator::Logistic, TrendIndicator::Linear] {
            let data = data(trend, false);
            let mut model = Model::new(&data, false).unwrap();
            let split = Split::new(&model.inputs);
            let mut f = |x: &[f64], g: &mut [f64]| model.eval(x, g);
            let mut x0 = vec![0.0; X.len()];
            x0[0] = 0.5;
            let settings = Settings::new(&Default::default());
            let x_lbfgs = minimize(&mut f, x0.clone(), &settings).unwrap();
            let x_split = split.minimize(&mut f, &x0, &settings).unwrap();
            let mut g = vec![0.0; X.len()];
            let (f_lbfgs, f_split) = (f(&x_lbfgs, &mut g).unwrap(), f(&x_split, &mut g).unwrap());
            assert!(
                f_split <= f_lbfgs + 1e-4 * f_lbfgs.abs(),
                "{trend:?}: L-BFGS reached {f_lbfgs} but split {f_split}"
            );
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
            // Logistic fits are far more sensitive to rounding: scaling the
            // features by 1 + 1e-14 moves the daily logistic forecasts
            // anywhere from 0.1% to 1.3% of the range away from Python's.
            let tolerance = if opts.growth == GrowthType::Logistic {
                2.0 * tolerance
            } else {
                tolerance
            };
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
        Prophet, ProphetOptions, TrainingData,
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

    /// A week of 5-minute data with daily seasonality.
    fn five_minute() -> TrainingData {
        let n = 7 * 288;
        let ds = (0..n).map(|i| 1_700_000_000 + 300 * i as i64).collect();
        let y = (0..n)
            .map(|i| {
                let day = i as f64 / 288.0;
                (100.0 + day) * (1.0 + 0.2 * (day * std::f64::consts::TAU).sin())
                    + 3.0 * (i as f64 * 1.7).sin()
            })
            .collect();
        TrainingData::new(ds, y).unwrap()
    }

    fn pack(p: &OptimizedParams) -> Vec<f64> {
        let mut x = vec![p.k, p.m];
        x.extend(&p.delta);
        x.extend(&p.beta);
        x.push(f64::from(p.sigma_obs).ln());
        x
    }

    /// `NativeOptimizer` is a port of Stan's L-BFGS, so from the same
    /// starting point it should take the same steps as Stan, up to rounding.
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
            // Long enough to project each trend segment separately.
            (
                "multiplicative, 5-minute",
                ProphetOptions {
                    seasonality_mode: FeatureMode::Multiplicative,
                    ..Default::default()
                },
                five_minute(),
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
                let native = NativeOptimizer::new()
                    .optimize(&init, &stan_data, &optimize_opts)
                    .unwrap();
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

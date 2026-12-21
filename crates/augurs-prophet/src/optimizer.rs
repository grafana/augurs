//! Methods for optimizing the Prophet model.
//!
//! This module contains the `Optimize` trait, which represents
//! a way of finding the optimal parameters for the Prophet model
//! given the data.
//!
//! The original Prophet library uses Stan for this; specifically,
//! it uses the `optimize` command of Stan to find the maximum
//! likelihood estimate (or maximum a-priori estimates) of the
//! parameters.
//!
//! [`NativeOptimizer`](crate::NativeOptimizer) does the same in pure Rust,
//! and is the recommended implementation. The deprecated `cmdstan` and
//! `wasmstan` features provide implementations which run Stan itself.

use std::{fmt, sync::Arc};

use crate::positive_float::PositiveFloat;

/// The initial parameters for the optimization.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct InitialParams {
    /// Base trend growth rate.
    pub k: f64,
    /// Trend offset.
    pub m: f64,
    /// Trend rate adjustments, length s in data.
    pub delta: Vec<f64>,
    /// Regressor coefficients, length k in data.
    pub beta: Vec<f64>,
    /// Observation noise.
    pub sigma_obs: PositiveFloat,
}

/// The type of trend to use.
#[derive(Clone, Debug, Copy, Eq, PartialEq)]
pub enum TrendIndicator {
    /// Linear trend (default).
    Linear,
    /// Logistic trend.
    Logistic,
    /// Flat trend.
    Flat,
}

#[cfg(feature = "serde")]
impl serde::Serialize for TrendIndicator {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        serializer.serialize_u8(match self {
            Self::Linear => 0,
            Self::Logistic => 1,
            Self::Flat => 2,
        })
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for TrendIndicator {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
        D::Error: serde::de::Error,
    {
        let value = u8::deserialize(deserializer)?;
        match value {
            0 => Ok(Self::Linear),
            1 => Ok(Self::Logistic),
            2 => Ok(Self::Flat),
            _ => Err(serde::de::Error::custom("invalid trend indicator")),
        }
    }
}

/// Data for the Prophet model.
#[derive(Clone, Debug, PartialEq)]
#[allow(non_snake_case)]
pub struct Data {
    /// Number of time periods.
    pub T: i32,
    /// Time series, length n.
    pub y: Vec<f64>,
    /// Time, length n.
    pub t: Vec<f64>,
    /// Capacities for logistic trend, length n.
    pub cap: Vec<f64>,
    /// Number of changepoints.
    pub S: i32,
    /// Times of trend changepoints, length s.
    pub t_change: Vec<f64>,
    /// The type of trend to use.
    pub trend_indicator: TrendIndicator,
    /// Number of regressors.
    /// Must be greater than or equal to 1.
    pub K: i32,
    /// Indicator of additive features, length k.
    pub s_a: Vec<i32>,
    /// Indicator of multiplicative features, length k.
    pub s_m: Vec<i32>,
    /// Regressors, shape (n, k).
    ///
    /// This is stored as a `Vec<f64>` rather than a nested `Vec<Vec<f64>>`
    /// because passing such a struct by reference is tricky in Rust, since
    /// it can't be dereferenced to a `&[&[f64]]` (which would be ideal).
    ///
    /// However, when serialized to JSON, it is converted to a nested array
    /// of arrays, which is what cmdstan expects.
    pub X: Vec<f64>,
    /// Scale on seasonality prior.
    pub sigmas: Vec<PositiveFloat>,
    /// Scale on changepoints prior.
    /// Must be greater than 0.
    pub tau: PositiveFloat,
}

#[cfg(feature = "serde")]
impl serde::Serialize for Data {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        use serde::ser::{SerializeSeq, SerializeStruct};

        /// A serializer which serializes X, a flat slice of f64s, as an sequence of sequences,
        /// with each one having length equal to the second field.
        struct XSerializer<'a>(&'a [f64], usize);

        impl serde::Serialize for XSerializer<'_> {
            fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
            where
                S: serde::Serializer,
            {
                if self.1 == 0 {
                    return Err(serde::ser::Error::custom(
                        "Invalid value for K: cannot be zero",
                    ));
                }
                let chunk_size = self.1;
                let mut outer = serializer.serialize_seq(Some(self.0.len() / chunk_size))?;
                for chunk in self.0.chunks(chunk_size) {
                    outer.serialize_element(&chunk)?;
                }
                outer.end()
            }
        }

        let mut s = serializer.serialize_struct("Data", 13)?;
        let x = XSerializer(&self.X, self.K as usize);
        s.serialize_field("T", &self.T)?;
        s.serialize_field("y", &self.y)?;
        s.serialize_field("t", &self.t)?;
        s.serialize_field("cap", &self.cap)?;
        s.serialize_field("S", &self.S)?;
        s.serialize_field("t_change", &self.t_change)?;
        s.serialize_field("trend_indicator", &self.trend_indicator)?;
        s.serialize_field("K", &self.K)?;
        s.serialize_field("s_a", &self.s_a)?;
        s.serialize_field("s_m", &self.s_m)?;
        s.serialize_field("X", &x)?;
        s.serialize_field("sigmas", &self.sigmas)?;
        s.serialize_field("tau", &self.tau)?;
        s.end()
    }
}

/// The algorithm to use for optimization. One of: 'BFGS', 'LBFGS', 'Newton'.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum Algorithm {
    /// Use the Newton algorithm.
    Newton,
    /// Use the Broyden-Fletcher-Goldfarb-Shanno (BFGS) algorithm.
    Bfgs,
    /// Use the Limited-memory BFGS (L-BFGS) algorithm.
    Lbfgs,
}

impl fmt::Display for Algorithm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = match self {
            Self::Lbfgs => "lbfgs",
            Self::Newton => "newton",
            Self::Bfgs => "bfgs",
        };
        f.write_str(s)
    }
}

/// Arguments for optimization.
///
/// Options left as `None` take the optimizer's defaults. Set them with the
/// `with_*` methods, such as `OptimizeOpts::default().with_iter(10_000)`.
#[derive(Default, Debug, Clone)]
#[non_exhaustive]
pub struct OptimizeOpts {
    /// Algorithm to use.
    pub algorithm: Option<Algorithm>,
    /// The random seed to use for the optimization.
    pub seed: Option<u32>,
    /// The chain id to advance the PRNG.
    pub chain: Option<u32>,
    /// Line search step size for first iteration.
    pub init_alpha: Option<f64>,
    /// Convergence tolerance on changes in objective function value.
    pub tol_obj: Option<f64>,
    /// Convergence tolerance on relative changes in objective function value.
    pub tol_rel_obj: Option<f64>,
    /// Convergence tolerance on the norm of the gradient.
    pub tol_grad: Option<f64>,
    /// Convergence tolerance on the relative norm of the gradient.
    pub tol_rel_grad: Option<f64>,
    /// Convergence tolerance on changes in parameter value.
    pub tol_param: Option<f64>,
    /// Size of the history for the L-BFGS Hessian approximation. Stan's
    /// default is 5. [`NativeOptimizer`](crate::NativeOptimizer) uses 40
    /// instead for a logistic trend with at least 10,000 points, where 5 is
    /// too few for L-BFGS to converge in a reasonable number of iterations.
    pub history_size: Option<u32>,
    /// Whether L-BFGS optimizes the changepoints' rate adjustments `delta`
    /// as `u² - v²` rather than directly, as Stan does. Their Laplace prior's
    /// `|delta|` then becomes `u² + v²`, which is smooth where `|delta|` has
    /// a kink at 0, and the optimum is the same. Only
    /// [`NativeOptimizer`](crate::NativeOptimizer) uses this. It defaults to
    /// `true` for a logistic trend with at least 10,000 points, where
    /// splitting speeds L-BFGS up and keeps it from occasionally stopping far
    /// short of the optimum, and to `false` otherwise.
    pub split_delta: Option<bool>,
    /// Total number of iterations.
    pub iter: Option<u32>,
    /// When `true`, use the Jacobian matrix to approximate the Hessian.
    /// Default is `false`.
    pub jacobian: Option<bool>,
    /// How frequently to emit convergence statistics, in number of iterations.
    pub refresh: Option<u32>,
}

/// Arguments for MCMC sampling, with the No-U-Turn sampler.
///
/// Options left as `None` take CmdStan's defaults. Set them with the `with_*`
/// methods, such as `SampleOpts::default().with_chains(2)`.
#[derive(Default, Debug, Clone)]
#[non_exhaustive]
pub struct SampleOpts {
    /// The number of chains. Defaults to 4.
    pub chains: Option<u32>,
    /// The number of warmup (adaptation) iterations in each chain, whose
    /// draws are discarded. Defaults to 1000.
    ///
    /// As in Stan, with fewer than 150 (too few for the adaptation's three
    /// stages) only the step size is adapted, not the metric, so sampling is
    /// slower.
    pub warmup: Option<u32>,
    /// The number of draws from each chain. Defaults to 1000.
    pub samples: Option<u32>,
    /// The random seed of the sampler. Defaults to a random one.
    ///
    /// Predictions' intervals are simulated with other random numbers, so
    /// with a seed the draws are reproducible but intervals vary slightly.
    pub seed: Option<u64>,
    /// The average acceptance statistic that step size adaptation aims for,
    /// between 0 and 1. Raising it towards 1 gives smaller steps, which can
    /// remove divergences. Defaults to 0.8.
    pub adapt_delta: Option<f64>,
    /// The maximum depth of each trajectory's tree, so each iteration takes
    /// at most `2^max_treedepth` steps. Defaults to 10.
    pub max_treedepth: Option<u32>,
    /// Whether chains integrating out `beta`, as
    /// [`NativeOptimizer`](crate::NativeOptimizer) does for a logistic trend
    /// with only additive features, start from different points rather than
    /// all from the initial values. Defaults to `true`.
    ///
    /// The first chain then starts where the trend fits best with the rate
    /// adjustments held at their initial values, and the others from `k` and
    /// `m` drawn uniformly from (-2, 2), as Stan's random initial values are.
    /// Set it to `false` to start every chain from the initial values.
    pub disperse_starts: Option<bool>,
    /// Whether to move chains integrating out `beta` that are far behind the
    /// best chain early in warmup to its position. Defaults to `true`.
    ///
    /// Each move logs a warning. A chain on that density can settle in a mode
    /// much poorer than the best and rarely leave it, but the move also takes
    /// chains out of any mode that holds much of the posterior's mass but has
    /// a lower density than the best. Set it to `false` to keep the chains
    /// independent; [`NativeOptimizer`](crate::NativeOptimizer) still warns
    /// if a chain's draws end up far below the best chain's.
    pub rescue_chains: Option<bool>,
}

setters!(OptimizeOpts {
    with_algorithm(algorithm: Algorithm),
    with_seed(seed: u32),
    with_chain(chain: u32),
    with_init_alpha(init_alpha: f64),
    with_tol_obj(tol_obj: f64),
    with_tol_rel_obj(tol_rel_obj: f64),
    with_tol_grad(tol_grad: f64),
    with_tol_rel_grad(tol_rel_grad: f64),
    with_tol_param(tol_param: f64),
    with_history_size(history_size: u32),
    with_split_delta(split_delta: bool),
    with_iter(iter: u32),
    with_jacobian(jacobian: bool),
    with_refresh(refresh: u32),
});

setters!(SampleOpts {
    with_chains(chains: u32),
    with_warmup(warmup: u32),
    with_samples(samples: u32),
    with_seed(seed: u64),
    with_adapt_delta(adapt_delta: f64),
    with_max_treedepth(max_treedepth: u32),
    with_disperse_starts(disperse_starts: bool),
    with_rescue_chains(rescue_chains: bool),
});

/// Draws from the posterior distribution of the parameters, from MCMC sampling.
///
/// Each field holds one value per draw, from every chain in turn.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Samples {
    /// Base trend growth rate.
    pub k: Vec<f64>,
    /// Trend offset.
    pub m: Vec<f64>,
    /// Observation noise.
    pub sigma_obs: Vec<PositiveFloat>,
    /// Trend rate adjustments.
    pub delta: Vec<Vec<f64>>,
    /// Regressor coefficients.
    pub beta: Vec<Vec<f64>>,
    /// How many draws ended in a divergence, a sign that the sampler may not
    /// have explored the posterior well.
    #[cfg_attr(feature = "serde", serde(default))]
    pub divergences: u32,
    /// How many draws stopped at the maximum tree depth, a sign that the
    /// sampler was inefficient.
    #[cfg_attr(feature = "serde", serde(default))]
    pub max_treedepth_hits: u32,
    /// How many chains were far behind the best early in warmup, so were
    /// moved to its position; see [`SampleOpts::rescue_chains`].
    #[cfg_attr(feature = "serde", serde(default))]
    pub rescued_chains: u32,
}

impl Samples {
    /// The number of draws.
    pub fn len(&self) -> usize {
        self.k.len()
    }

    /// Whether there are no draws.
    pub fn is_empty(&self) -> bool {
        self.k.is_empty()
    }

    /// The `i`th draw.
    pub(crate) fn draw(&self, i: usize) -> OptimizedParams {
        OptimizedParams {
            k: self.k[i],
            m: self.m[i],
            sigma_obs: self.sigma_obs[i],
            delta: self.delta[i].clone(),
            beta: self.beta[i].clone(),
            trend: Vec::new(),
        }
    }

    /// The mean of the draws, which, as in Prophet, gives the point
    /// predictions. `trend` is left empty: predicting doesn't use it.
    ///
    /// Returns `None` if there are no draws.
    pub(crate) fn mean(&self) -> Option<OptimizedParams> {
        let n = self.len() as f64;
        let mean = |x: &[f64]| x.iter().sum::<f64>() / n;
        let mean_rows = |rows: &[Vec<f64>]| {
            let mut sum = vec![0.0; rows.first().map_or(0, Vec::len)];
            for row in rows {
                sum.iter_mut().zip(row).for_each(|(s, x)| *s += x);
            }
            sum.into_iter().map(|s| s / n).collect()
        };
        let sigma_obs = self.sigma_obs.iter().map(|&s| f64::from(s)).sum::<f64>() / n;
        Some(OptimizedParams {
            k: mean(&self.k),
            m: mean(&self.m),
            sigma_obs: sigma_obs.try_into().ok()?,
            delta: mean_rows(&self.delta),
            beta: mean_rows(&self.beta),
            trend: Vec::new(),
        })
    }
}

/// The optimized parameters.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct OptimizedParams {
    /// Base trend growth rate.
    pub k: f64,
    /// Trend offset.
    pub m: f64,
    /// Observation noise.
    pub sigma_obs: PositiveFloat,
    /// Trend rate adjustments.
    pub delta: Vec<f64>,
    /// Regressor coefficients.
    pub beta: Vec<f64>,
    /// Transformed trend.
    pub trend: Vec<f64>,
}

/// An error that occurred during the optimization procedure.
#[derive(Debug, thiserror::Error)]
#[error(transparent)]
pub struct Error(
    /// The kind of error that occurred.
    ///
    /// This is a private field so that we can evolve
    /// the `ErrorKind` enum without breaking changes.
    #[from]
    ErrorKind,
);

impl Error {
    /// A static string error.
    pub fn static_str(s: &'static str) -> Self {
        Self(ErrorKind::StaticStr(s))
    }

    /// A string error.
    pub fn string(s: String) -> Self {
        Self(ErrorKind::String(s))
    }

    /// A custom error, which is any type that implements `std::error::Error`.
    pub fn custom<E: std::error::Error + 'static>(e: E) -> Self {
        Self(ErrorKind::Custom(Box::new(e)))
    }
}

#[derive(Debug, thiserror::Error)]
enum ErrorKind {
    #[error("Error in optimization: {0}")]
    StaticStr(&'static str),
    #[error("Error in optimization: {0}")]
    String(String),
    #[error("Error in optimization: {0}")]
    Custom(#[from] Box<dyn std::error::Error>),
}

/// A type that can run maximum likelihood estimation optimization
/// for the Prophet model.
pub trait Optimizer: std::fmt::Debug {
    /// Find the maximum likelihood estimate of the parameters given the
    /// data, initial parameters and optimization options.
    fn optimize(
        &self,
        init: &InitialParams,
        data: &Data,
        opts: &OptimizeOpts,
    ) -> Result<OptimizedParams, Error>;

    /// Draw samples from the posterior distribution of the parameters by
    /// MCMC, starting every chain from `init`.
    ///
    /// The default implementation returns an error: only
    /// [`NativeOptimizer`](crate::NativeOptimizer) can sample.
    fn sample(
        &self,
        init: &InitialParams,
        data: &Data,
        opts: &SampleOpts,
    ) -> Result<Samples, Error> {
        let _ = (init, data, opts);
        Err(Error::static_str(
            "this optimizer does not support MCMC sampling",
        ))
    }
}

/// An implementation of `Optimize` which simply delegates to the
/// `Arc`'s inner type. This enables thread-safe sharing of optimizers
/// while maintaining the ability to use dynamic dispatch.
impl Optimizer for Arc<dyn Optimizer> {
    fn optimize(
        &self,
        init: &InitialParams,
        data: &Data,
        opts: &OptimizeOpts,
    ) -> Result<OptimizedParams, Error> {
        (**self).optimize(init, data, opts)
    }

    fn sample(
        &self,
        init: &InitialParams,
        data: &Data,
        opts: &SampleOpts,
    ) -> Result<Samples, Error> {
        (**self).sample(init, data, opts)
    }
}

/// Delegates to the referenced optimizer, so that one can fit several models.
impl<O: Optimizer + ?Sized> Optimizer for &O {
    fn optimize(
        &self,
        init: &InitialParams,
        data: &Data,
        opts: &OptimizeOpts,
    ) -> Result<OptimizedParams, Error> {
        (**self).optimize(init, data, opts)
    }

    fn sample(
        &self,
        init: &InitialParams,
        data: &Data,
        opts: &SampleOpts,
    ) -> Result<Samples, Error> {
        (**self).sample(init, data, opts)
    }
}

#[cfg(test)]
pub(crate) mod mock_optimizer {
    use std::cell::RefCell;

    use super::*;

    #[derive(Debug, Clone)]
    pub(crate) struct OptimizeCall {
        pub init: InitialParams,
        pub data: Data,
        pub _opts: OptimizeOpts,
    }

    /// A mock optimizer that records the optimization call.
    #[derive(Clone, Debug)]
    pub(crate) struct MockOptimizer {
        /// The optimization call.
        ///
        /// This will be updated by the mock optimizer when
        /// [`Optimizer::optimize`] is called.
        // [`Optimizer::optimize`] takes self by reference,
        // so we need to store the call in a RefCell.
        pub call: RefCell<Option<OptimizeCall>>,
    }

    impl MockOptimizer {
        /// Create a new mock optimizer.
        pub(crate) fn new() -> Self {
            Self {
                call: RefCell::new(None),
            }
        }

        /// Take the optimization call out of the mock.
        pub(crate) fn take_call(&self) -> Option<OptimizeCall> {
            self.call.borrow_mut().take()
        }
    }

    impl Optimizer for MockOptimizer {
        fn optimize(
            &self,
            init: &InitialParams,
            data: &Data,
            opts: &OptimizeOpts,
        ) -> Result<OptimizedParams, Error> {
            *self.call.borrow_mut() = Some(OptimizeCall {
                init: init.clone(),
                data: data.clone(),
                _opts: opts.clone(),
            });
            Ok(OptimizedParams {
                k: init.k,
                m: init.m,
                sigma_obs: init.sigma_obs,
                delta: init.delta.clone(),
                beta: init.beta.clone(),
                trend: Vec::new(),
            })
        }
    }
}

#[cfg(test)]
mod tests {

    #[cfg(feature = "serde")]
    #[test]
    fn serialize_data() {
        use super::*;
        let data = Data {
            T: 3,
            y: vec![1.0, 2.0, 3.0],
            t: vec![0.0, 1.0, 2.0],
            X: vec![1.0, 2.0, 3.0, 1.0, 2.0, 3.0],
            sigmas: vec![
                1.0.try_into().unwrap(),
                2.0.try_into().unwrap(),
                3.0.try_into().unwrap(),
            ],
            tau: 1.0.try_into().unwrap(),
            K: 2,
            s_a: vec![1, 1, 1],
            s_m: vec![0, 0, 0],
            cap: vec![0.0, 0.0, 0.0],
            S: 2,
            t_change: vec![0.0, 0.0, 0.0],
            trend_indicator: TrendIndicator::Linear,
        };
        let serialized = serde_json::to_string_pretty(&data).unwrap();
        pretty_assertions::assert_eq!(
            serialized,
            r#"{
  "T": 3,
  "y": [
    1.0,
    2.0,
    3.0
  ],
  "t": [
    0.0,
    1.0,
    2.0
  ],
  "cap": [
    0.0,
    0.0,
    0.0
  ],
  "S": 2,
  "t_change": [
    0.0,
    0.0,
    0.0
  ],
  "trend_indicator": 0,
  "K": 2,
  "s_a": [
    1,
    1,
    1
  ],
  "s_m": [
    0,
    0,
    0
  ],
  "X": [
    [
      1.0,
      2.0
    ],
    [
      3.0,
      1.0
    ],
    [
      2.0,
      3.0
    ]
  ],
  "sigmas": [
    1.0,
    2.0,
    3.0
  ],
  "tau": 1.0
}"#
        );
    }
}

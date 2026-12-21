use std::{borrow::Cow, collections::HashMap};

use augurs_core::FloatIterExt;
use itertools::{izip, Itertools};
use rand::{distr::Uniform, rngs::SmallRng, Rng, RngExt};
use statrs::distribution::{ContinuousCDF, Laplace, Normal, Poisson};

use crate::{
    features::DistinctRows,
    optimizer::{OptimizedParams, Samples},
    Error, GrowthType, PredictionData, Prophet, TimestampSeconds,
};

use super::prep::{ComponentName, FeatureName, Features, Modes, ProcessedData, Scales};

/// The prediction for a feature.
///
/// 'Feature' could refer to the forecasts themselves (`yhat`)
/// or any of the other component features which contribute to
/// the final estimate, such as trend, seasonality, seasonalities,
/// regressors or holidays.
#[derive(Debug, Default, Clone)]
pub struct FeaturePrediction {
    /// The point estimate for this feature.
    pub point: Vec<f64>,
    /// The lower estimate for this feature.
    ///
    /// Only present if `uncertainty_samples` was greater than zero
    /// when the model was created.
    pub lower: Option<Vec<f64>>,
    /// The upper estimate for this feature.
    ///
    /// Only present if `uncertainty_samples` was greater than zero
    /// when the model was created.
    pub upper: Option<Vec<f64>>,
}

#[derive(Debug, Default)]
pub(super) struct FeaturePredictions {
    /// Contribution of the additive terms in the model.
    ///
    /// This includes additive seasonalities, holidays and regressors.
    pub(super) additive: FeaturePrediction,
    /// Contribution of the multiplicative terms in the model.
    ///
    /// This includes multiplicative seasonalities, holidays and regressors.
    pub(super) multiplicative: FeaturePrediction,
    /// Mapping from holiday name to the contribution of that holiday.
    pub(super) holidays: HashMap<String, FeaturePrediction>,
    /// The combined contribution of all holidays, if there are any.
    pub(super) holidays_total: Option<FeaturePrediction>,
    /// The combined contribution of the additive regressors, if there are any.
    pub(super) extra_regressors_additive: Option<FeaturePrediction>,
    /// The combined contribution of the multiplicative regressors, if there are any.
    pub(super) extra_regressors_multiplicative: Option<FeaturePrediction>,
    /// Mapping from regressor name to the contribution of that regressor.
    pub(super) regressors: HashMap<String, FeaturePrediction>,
    /// Mapping from seasonality name to the contribution of that seasonality.
    pub(super) seasonalities: HashMap<String, FeaturePrediction>,
}

/// Predictions from a Prophet model.
///
/// The `yhat` field contains the forecasts for the input time series.
/// All other fields contain individual components of the model which
/// contribute towards the final `yhat` estimate.
///
/// Certain fields (such as `cap` and `floor`) may be `None` if the
/// model did not use them (e.g. the model was not configured to use
/// logistic trend).
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Predictions {
    /// The timestamps of the forecasts.
    pub ds: Vec<TimestampSeconds>,

    /// Forecasts of the input time series `y`.
    pub yhat: FeaturePrediction,

    /// The trend contribution at each time point.
    pub trend: FeaturePrediction,

    /// The cap for the logistic growth.
    ///
    /// Will only be `Some` if the model used [`GrowthType::Logistic`](crate::GrowthType::Logistic).
    pub cap: Option<Vec<f64>>,
    /// The floor for the logistic growth.
    ///
    /// Will only be `Some` if the model used [`GrowthType::Logistic`](crate::GrowthType::Logistic)
    /// and the floor was provided in the input data.
    pub floor: Option<Vec<f64>>,

    /// The combined combination of all _additive_ components.
    ///
    /// This includes seasonalities, holidays and regressors if their mode
    /// was configured to be [`FeatureMode::Additive`](crate::FeatureMode::Additive).
    pub additive: FeaturePrediction,

    /// The combined combination of all _multiplicative_ components.
    ///
    /// This includes seasonalities, holidays and regressors if their mode
    /// was configured to be [`FeatureMode::Multiplicative`](crate::FeatureMode::Multiplicative).
    pub multiplicative: FeaturePrediction,

    /// Mapping from holiday name to that holiday's contribution.
    pub holidays: HashMap<String, FeaturePrediction>,

    /// The combined contribution of all holidays, Prophet's `holidays`
    /// column, if the model has any holidays.
    pub holidays_total: Option<FeaturePrediction>,

    /// The combined contribution of the additive regressors, Prophet's
    /// `extra_regressors_additive` column, if the model has any.
    pub extra_regressors_additive: Option<FeaturePrediction>,

    /// The combined contribution of the multiplicative regressors, Prophet's
    /// `extra_regressors_multiplicative` column, if the model has any.
    pub extra_regressors_multiplicative: Option<FeaturePrediction>,

    /// Mapping from seasonality name to that seasonality's contribution.
    pub seasonalities: HashMap<String, FeaturePrediction>,

    /// Mapping from regressor name to that regressor's contribution.
    pub regressors: HashMap<String, FeaturePrediction>,
}

/// Whether to include the historical dates in the future dataframe for predictions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IncludeHistory {
    /// Include the historical dates in the future dataframe.
    Yes,
    /// Do not include the historical dates in the future data frame.
    No,
}

impl<O> Prophet<O> {
    /// Predict trend.
    pub(super) fn predict_trend(
        &self,
        t: &[f64],
        cap: &Option<Vec<f64>>,
        floor: &[f64],
        changepoints_t: &[f64],
        params: &OptimizedParams,
        y_scale: f64,
    ) -> Result<FeaturePrediction, Error> {
        let point = match (self.opts.growth, cap) {
            (GrowthType::Linear, _) => {
                Self::piecewise_linear(t, &params.delta, params.k, params.m, changepoints_t)
                    .zip(floor)
                    .map(|(trend, flr)| trend * y_scale + flr)
                    .collect_vec()
            }
            (GrowthType::Logistic, Some(cap)) => {
                Self::piecewise_logistic(t, cap, &params.delta, params.k, params.m, changepoints_t)
                    .zip(floor)
                    .map(|(trend, flr)| trend * y_scale + flr)
                    .collect_vec()
            }
            (GrowthType::Logistic, None) => return Err(Error::MissingCap),
            (GrowthType::Flat, _) => Self::flat_trend(t, params.m)
                .zip(floor)
                .map(|(trend, flr)| trend * y_scale + flr)
                .collect_vec(),
        };
        Ok(FeaturePrediction {
            point,
            lower: None,
            upper: None,
        })
    }

    fn piecewise_linear<'a>(
        t: &'a [f64],
        deltas: &'a [f64],
        k: f64,
        m: f64,
        changepoints_t: &'a [f64],
    ) -> impl Iterator<Item = f64> + 'a {
        // The rate and offset in force after each changepoint, as running sums
        // over the changepoints in time order, so each point needs only the
        // number of changepoints at or before it rather than a pass over them all.
        let mut changepoints =
            izip!(changepoints_t.iter().copied(), deltas.iter().copied()).collect_vec();
        changepoints.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut k_m = Vec::with_capacity(changepoints.len() + 1);
        k_m.push((k, m));
        for &(cp_t, delta) in &changepoints {
            let (k, m) = k_m[k_m.len() - 1];
            k_m.push((k + delta, m - cp_t * delta));
        }
        let changepoints_t = changepoints.iter().map(|(cp_t, _)| *cp_t).collect_vec();
        Self::in_force(t, changepoints_t, k_m).map(|(t, (k, m))| t * k + m)
    }

    /// Pair each point of `t` with the value in force at it: `values[n]`,
    /// where `n` is the number of the sorted `changepoints_t` at or before it.
    fn in_force<'a, T: Copy + 'a>(
        t: &'a [f64],
        changepoints_t: Vec<f64>,
        values: Vec<T>,
    ) -> impl Iterator<Item = (f64, T)> + 'a {
        debug_assert_eq!(values.len(), changepoints_t.len() + 1);
        // `t` is normally sorted, so carry the count over from the previous
        // point, starting again with a binary search when `t` goes backwards.
        let mut n_before = 0;
        t.iter().map(move |&t| {
            if n_before > 0 && changepoints_t[n_before - 1] > t {
                n_before = changepoints_t.partition_point(|&cp_t| cp_t <= t);
            }
            while n_before < changepoints_t.len() && changepoints_t[n_before] <= t {
                n_before += 1;
            }
            (t, values[n_before])
        })
    }

    fn piecewise_logistic<'a>(
        t: &'a [f64],
        cap: &'a [f64],
        deltas: &'a [f64],
        k: f64,
        m: f64,
        changepoints_t: &'a [f64],
    ) -> impl Iterator<Item = f64> + 'a {
        // Compute offset changes.
        let k_cum = std::iter::once(k)
            .chain(deltas.iter().scan(k, |state, delta| {
                *state += delta;
                Some(*state)
            }))
            .collect_vec();
        let mut gammas = vec![0.0; changepoints_t.len()];
        let mut gammas_sum = 0.0;
        for (i, t_s) in changepoints_t.iter().enumerate() {
            gammas[i] = (t_s - m - gammas_sum) * (1.0 - k_cum[i] / k_cum[i + 1]);
            gammas_sum += gammas[i];
        }

        // The rate and offset in force after each changepoint, as running sums
        // over the changepoints in time order, like `piecewise_linear`.
        let mut changepoints = izip!(changepoints_t.iter().copied(), deltas, gammas).collect_vec();
        changepoints.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut k_m = Vec::with_capacity(changepoints.len() + 1);
        k_m.push((k, m));
        for &(_, delta, gamma) in &changepoints {
            let (k, m) = k_m[k_m.len() - 1];
            k_m.push((k + delta, m + gamma));
        }
        let changepoints_t = changepoints.iter().map(|(cp_t, ..)| *cp_t).collect_vec();
        izip!(cap, Self::in_force(t, changepoints_t, k_m))
            .map(|(cap, (t, (k, m)))| cap / (1.0 + (-k * (t - m)).exp()))
    }

    /// Evaluate the flat trend function.
    fn flat_trend(t: &[f64], m: f64) -> impl Iterator<Item = f64> {
        std::iter::repeat_n(m, t.len())
    }

    /// Predict seasonality, holidays and added regressors.
    pub(super) fn predict_features(
        &self,
        features: &Features,
        params: &OptimizedParams,
        y_scale: f64,
    ) -> Result<FeaturePredictions, Error> {
        let Features {
            features,
            component_columns,
            modes,
            ..
        } = features;
        let predict_feature = |col, f: fn(String) -> ComponentName| {
            Self::predict_components(col, &features.data, &params.beta, y_scale, modes, f)
        };
        Ok(FeaturePredictions {
            additive: Self::predict_feature(
                &component_columns.additive,
                &features.data,
                &params.beta,
                y_scale,
                true,
            ),
            multiplicative: Self::predict_feature(
                &component_columns.multiplicative,
                &features.data,
                &params.beta,
                y_scale,
                false,
            ),
            holidays: predict_feature(&component_columns.holidays, ComponentName::Holiday),
            holidays_total: component_columns.all_holidays.contains(&1).then(|| {
                Self::predict_feature(
                    &component_columns.all_holidays,
                    &features.data,
                    &params.beta,
                    y_scale,
                    modes.additive.contains(&ComponentName::Holidays),
                )
            }),
            extra_regressors_additive: component_columns.regressors_additive.contains(&1).then(
                || {
                    Self::predict_feature(
                        &component_columns.regressors_additive,
                        &features.data,
                        &params.beta,
                        y_scale,
                        true,
                    )
                },
            ),
            extra_regressors_multiplicative: component_columns
                .regressors_multiplicative
                .contains(&1)
                .then(|| {
                    Self::predict_feature(
                        &component_columns.regressors_multiplicative,
                        &features.data,
                        &params.beta,
                        y_scale,
                        false,
                    )
                }),
            seasonalities: predict_feature(
                &component_columns.seasonalities,
                ComponentName::Seasonality,
            ),
            regressors: predict_feature(&component_columns.regressors, ComponentName::Regressor),
        })
    }

    fn predict_components(
        component_columns: &HashMap<String, Vec<i32>>,
        #[allow(non_snake_case)] X: &[Vec<f64>],
        beta: &[f64],
        y_scale: f64,
        modes: &Modes,
        make_mode: impl Fn(String) -> ComponentName,
    ) -> HashMap<String, FeaturePrediction> {
        component_columns
            .iter()
            .map(|(name, component_col)| {
                (
                    name.clone(),
                    Self::predict_feature(
                        component_col,
                        X,
                        beta,
                        y_scale,
                        modes.additive.contains(&make_mode(name.clone())),
                    ),
                )
            })
            .collect()
    }

    pub(super) fn predict_feature(
        component_col: &[i32],
        #[allow(non_snake_case)] X: &[Vec<f64>],
        beta: &[f64],
        y_scale: f64,
        is_additive: bool,
    ) -> FeaturePrediction {
        let beta_c = component_col
            .iter()
            .copied()
            .zip(beta)
            .map(|(x, b)| x as f64 * b)
            .collect_vec();
        // Matrix multiply `beta_c` and `x`.
        let mut point = vec![0.0; X[0].len()];
        for (feature, b) in izip!(X, beta_c) {
            for (p, x) in izip!(point.iter_mut(), feature) {
                *p += b * x;
            }
        }
        if is_additive {
            point.iter_mut().for_each(|x| *x *= y_scale);
        }
        FeaturePrediction {
            point,
            lower: None,
            upper: None,
        }
    }

    /// With MCMC, set each component's interval to the percentiles of its
    /// values under the draws, as Prophet does.
    pub(super) fn component_intervals(
        &self,
        features: &Features,
        samples: &Samples,
        components: &mut FeaturePredictions,
        y_scale: f64,
    ) {
        let Features {
            features,
            component_columns: columns,
            modes,
            ..
        } = features;
        let width = *self.opts.interval_width;
        let (lower_p, upper_p) = (100.0 * (1.0 - width) / 2.0, 100.0 * (1.0 + width) / 2.0);
        let n = components.additive.point.len();
        let n_draws = samples.len();
        let set = |mask: &[i32], additive: bool, p: &mut FeaturePrediction| {
            let scale = if additive { y_scale } else { 1.0 };
            let coefs = samples
                .beta
                .iter()
                .map(|beta| coefficients(mask, beta, scale))
                .collect_vec();
            // A component's values only depend on its features, so its
            // interval is the same at every point with the same features.
            let columns = izip!(&features.data, mask)
                .filter(|(_, &m)| m != 0)
                .map(|(column, _)| column.as_slice())
                .collect_vec();
            let rows = DistinctRows::new(&columns, n);
            let (mut lower, mut upper) = (vec![0.0; rows.len()], vec![0.0; rows.len()]);
            let mut bounds = Bounds::new(lower_p, upper_p);
            let mut values = vec![0.0; BLOCK * n_draws];
            let mut at_point = vec![0.0; n_draws];
            for (b, block) in rows.first.chunks(BLOCK).enumerate() {
                // The values of each draw in turn, then each point's.
                for (d, coef) in coefs.iter().enumerate() {
                    weighted_sum(
                        &features.data,
                        coef,
                        block,
                        &mut values[d * BLOCK..][..block.len()],
                    );
                }
                for (j, &i) in block.iter().enumerate() {
                    for (d, v) in at_point.iter_mut().enumerate() {
                        *v = values[d * BLOCK + j];
                    }
                    let r = b * BLOCK + j;
                    (lower[r], upper[r]) = bounds.next(&mut at_point, p.point[i]);
                }
            }
            p.lower = Some(rows.of_row.iter().map(|&r| lower[r as usize]).collect());
            p.upper = Some(rows.of_row.iter().map(|&r| upper[r as usize]).collect());
        };
        set(&columns.additive, true, &mut components.additive);
        set(
            &columns.multiplicative,
            false,
            &mut components.multiplicative,
        );
        if let Some(total) = &mut components.holidays_total {
            let additive = modes.additive.contains(&ComponentName::Holidays);
            set(&columns.all_holidays, additive, total);
        }
        if let Some(total) = &mut components.extra_regressors_additive {
            set(&columns.regressors_additive, true, total);
        }
        if let Some(total) = &mut components.extra_regressors_multiplicative {
            set(&columns.regressors_multiplicative, false, total);
        }
        let named = [
            (
                &columns.holidays,
                &mut components.holidays,
                ComponentName::Holiday as fn(_) -> _,
            ),
            (
                &columns.seasonalities,
                &mut components.seasonalities,
                ComponentName::Seasonality,
            ),
            (
                &columns.regressors,
                &mut components.regressors,
                ComponentName::Regressor,
            ),
        ];
        for (masks, predictions, component) in named {
            for (name, p) in predictions.iter_mut() {
                let additive = modes.additive.contains(&component(name.clone()));
                set(&masks[name], additive, p);
            }
        }
    }

    /// Set the intervals of `yhat` and the trend, from `uncertainty_samples`
    /// simulations of the posterior predictive distribution, as Prophet does.
    ///
    /// `draws` are the parameters to simulate from: the fitted ones, or the
    /// MCMC draws; see [`Prophet::simulate`]. Each simulation uses the next of
    /// `regressor_draws`' draws of each regressor forecast by its own model.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn predict_uncertainty(
        &self,
        df: &ProcessedData,
        features: &Features,
        draws: &[OptimizedParams],
        regressor_draws: &[RegressorDraws],
        changepoints_t: &[f64],
        yhat: &mut FeaturePrediction,
        trend: &mut FeaturePrediction,
        y_scale: f64,
    ) -> Result<(), Error> {
        let width = *self.opts.interval_width;
        let lower_p = 100.0 * (1.0 - width) / 2.0;
        let upper_p = 100.0 * (1.0 + width) / 2.0;
        let mut yhat_lower = yhat.point.clone();
        let mut yhat_upper = yhat.point.clone();
        let mut trend_lower = trend.point.clone();
        let mut trend_upper = trend.point.clone();

        // With one set of parameters, new changepoints are only sampled after
        // the history (`t > 1`), so up to its end every sample has the point
        // trend, and `yhat`'s interval is the observation noise around its
        // point prediction. Its quantiles are exact there, where sampling
        // would only estimate them. A width of 1 has infinite quantiles, so
        // then those points are sampled too, giving the extremes of their
        // samples as Prophet does. Forecast regressors only vary after the
        // history too.
        let sampled = if let ([params], true) = (draws, width < 1.0) {
            let noise_scale = *params.sigma_obs * y_scale;
            let z = Normal::standard();
            let lower = noise_scale * z.inverse_cdf(lower_p / 100.0);
            let upper = noise_scale * z.inverse_cdf(upper_p / 100.0);
            let mut sampled = Vec::new();
            for (i, t) in df.t.iter().enumerate() {
                if *t > 1.0 {
                    sampled.push(i);
                } else {
                    yhat_lower[i] += lower;
                    yhat_upper[i] += upper;
                }
            }
            sampled
        } else {
            (0..df.t.len()).collect()
        };

        if !sampled.is_empty() {
            let mut yhat_bounds = Bounds::new(lower_p, upper_p);
            let mut trend_bounds = Bounds::new(lower_p, upper_p);
            self.simulate(
                df,
                features,
                draws,
                regressor_draws,
                changepoints_t,
                y_scale,
                &sampled,
                |i, yhat_samples, trend_samples| {
                    (yhat_lower[i], yhat_upper[i]) = yhat_bounds.next(yhat_samples, yhat.point[i]);
                    (trend_lower[i], trend_upper[i]) =
                        trend_bounds.next(trend_samples, trend.point[i]);
                },
            )?;
        }

        yhat.lower = Some(yhat_lower);
        yhat.upper = Some(yhat_upper);
        trend.lower = Some(trend_lower);
        trend.upper = Some(trend_upper);
        Ok(())
    }

    /// Samples of `yhat` at each of `data`'s dates, in order of date, from
    /// the posterior predictive distribution, as Prophet's
    /// `predictive_samples` gives.
    ///
    /// Returns the samples, the `s`th sample's value at the `i`th date at
    /// `s * n + i` for `n` dates, and their number.
    pub(super) fn predictive_samples(
        &self,
        data: PredictionData,
    ) -> Result<(Vec<f64>, usize), Error> {
        let (Some(params), Some(changepoints_t), Some(scales)) =
            (&self.optimized, &self.changepoints_t, &self.scales)
        else {
            return Err(Error::ModelNotFit);
        };
        let df = self.setup_prediction_data(data, scales)?;
        let features = self.make_all_features(&df)?;
        let draws = self.param_draws(params);
        let n = df.t.len();
        let n_samples = self.samples_per_draw(draws.len()) * draws.len();
        let mut out = vec![0.0; n * n_samples];
        self.simulate(
            &df,
            &features,
            &draws,
            &[],
            changepoints_t,
            scales.y_scale,
            &(0..n).collect_vec(),
            |i, yhat_samples, _| {
                for (s, &v) in yhat_samples.iter().enumerate() {
                    out[s * n + i] = v;
                }
            },
        )?;
        Ok((out, n_samples))
    }

    /// The parameters to simulate from: the MCMC draws, or the fitted ones.
    pub(super) fn param_draws<'a>(
        &'a self,
        params: &'a OptimizedParams,
    ) -> Cow<'a, [OptimizedParams]> {
        match &self.samples {
            Some(samples) if !samples.is_empty() => {
                Cow::Owned((0..samples.len()).map(|i| samples.draw(i)).collect())
            }
            _ => Cow::Borrowed(std::slice::from_ref(params)),
        }
    }

    /// How many times to simulate each of `n_draws` parameters: as in
    /// Prophet, `uncertainty_samples / n_draws`, rounded up, and at least once.
    fn samples_per_draw(&self, n_draws: usize) -> usize {
        (self.opts.uncertainty_samples as usize)
            .div_ceil(n_draws)
            .max(1)
    }

    /// Simulate `yhat` and the trend at `rows` of `df` from the posterior
    /// predictive distribution, calling `sink` with each row and its samples
    /// of each.
    ///
    /// Each of `draws`, the parameters to simulate from, is simulated
    /// [`Prophet::samples_per_draw`] times. So, as in Prophet, each draw is
    /// simulated at least once, even with fewer `uncertainty_samples` than
    /// draws. The `s`th simulation uses the `s`th draw, wrapping around, of
    /// each of `regressor_draws`.
    #[allow(clippy::too_many_arguments)]
    fn simulate(
        &self,
        df: &ProcessedData,
        features: &Features,
        draws: &[OptimizedParams],
        regressor_draws: &[RegressorDraws],
        changepoints_t: &[f64],
        y_scale: f64,
        rows: &[usize],
        mut sink: impl FnMut(usize, &mut [f64], &mut [f64]),
    ) -> Result<(), Error> {
        let per_draw = self.samples_per_draw(draws.len());
        let n_samples = per_draw * draws.len();
        let t_max = df.t.iter().copied().nanmax(true);
        // A fast, non-cryptographic generator, seeded from the thread's.
        let mut rng: SmallRng = rand::make_rng();
        let mut trends = Vec::with_capacity(n_samples);
        for params in draws {
            for _ in 0..per_draw {
                trends.push(Self::sample_changepoints(
                    &mut rng,
                    t_max,
                    changepoints_t,
                    params,
                ));
            }
        }
        let noises = draws
            .iter()
            .map(|p| Normal::new(0.0, *p.sigma_obs).expect("sigma must be non-negative"))
            .collect_vec();
        let columns = &features.component_columns;
        let coefs = draws
            .iter()
            .map(|p| {
                (
                    coefficients(&columns.additive, &p.beta, y_scale),
                    coefficients(&columns.multiplicative, &p.beta, 1.0),
                )
            })
            .collect_vec();
        // Each forecast regressor's feature column, and its first row with draws.
        let regressor_draws = regressor_draws
            .iter()
            .map(|r| {
                let column = features
                    .features
                    .names
                    .iter()
                    .position(|n| matches!(n, FeatureName::Regressor(name) if *name == r.name))
                    .expect("each regressor has a feature column");
                (column, df.t.len() - r.n_rows(), r)
            })
            .collect_vec();
        // Hold the samples of one block of points at a time, grouped by
        // point, rather than every sample of every point.
        let mut add = vec![0.0; BLOCK];
        let mut mult = vec![0.0; BLOCK];
        let mut sample_add = vec![0.0; BLOCK];
        let mut sample_mult = vec![0.0; BLOCK];
        let mut yhat_samples = vec![0.0; BLOCK * n_samples];
        let mut trend_samples = vec![0.0; BLOCK * n_samples];
        for block in rows.chunks(BLOCK) {
            let t = block.iter().map(|&i| df.t[i]).collect_vec();
            let cap = df
                .cap_scaled
                .as_ref()
                .map(|cap| block.iter().map(|&i| cap[i]).collect_vec());
            let floor = block.iter().map(|&i| df.floor[i]).collect_vec();
            let (add, mult) = (&mut add[..block.len()], &mut mult[..block.len()]);
            for (s, (sample_changepoints_t, sample_params)) in trends.iter().enumerate() {
                // The components are the same in each of a draw's samples,
                // apart from the forecast regressors' values.
                let d = s / per_draw;
                if s % per_draw == 0 {
                    weighted_sum(&features.features.data, &coefs[d].0, block, add);
                    weighted_sum(&features.features.data, &coefs[d].1, block, mult);
                }
                let (add, mult) = if regressor_draws.is_empty() {
                    (&*add, &*mult)
                } else {
                    let sample_add = &mut sample_add[..block.len()];
                    let sample_mult = &mut sample_mult[..block.len()];
                    sample_add.copy_from_slice(add);
                    sample_mult.copy_from_slice(mult);
                    for &(column, first, draws) in &regressor_draws {
                        let draw = draws.draw(s);
                        let x = &features.features.data[column];
                        let (a, m) = (coefs[d].0[column], coefs[d].1[column]);
                        for (j, &i) in block.iter().enumerate() {
                            if let Some(r) = i.checked_sub(first) {
                                let change = draw[r] - x[i];
                                sample_add[j] += a * change;
                                sample_mult[j] += m * change;
                            }
                        }
                    }
                    (&*sample_add, &*sample_mult)
                };
                let sample_trend = self.predict_trend(
                    &t,
                    &cap,
                    &floor,
                    sample_changepoints_t,
                    sample_params,
                    y_scale,
                )?;
                for (j, (trend, mult, add)) in izip!(sample_trend.point, mult, add).enumerate() {
                    let noise = rng.sample::<f64, _>(noises[d]) * y_scale;
                    trend_samples[j * n_samples + s] = trend;
                    yhat_samples[j * n_samples + s] = trend * (1.0 + mult) + add + noise;
                }
            }
            for (j, &i) in block.iter().enumerate() {
                let samples = j * n_samples..(j + 1) * n_samples;
                sink(
                    i,
                    &mut yhat_samples[samples.clone()],
                    &mut trend_samples[samples],
                );
            }
        }
        Ok(())
    }

    /// Fill in the values of the regressors forecast by their own models, as
    /// Prophet does: after the history, their forecasts, replacing any
    /// given; up to its end, the training values where none were given.
    ///
    /// With `uncertainty`, also returns draws of their values after the
    /// history, for [`Prophet::predict_uncertainty`].
    pub(super) fn predict_regressors(
        &self,
        data: &mut PredictionData,
        scales: &Scales,
        uncertainty: bool,
    ) -> Result<Vec<RegressorDraws>, Error> {
        if self.regressor_predictors.is_empty() {
            return Ok(vec![]);
        }
        // The end of the history: its last date with a value.
        let end = scales.start + scales.t_scale as TimestampSeconds;
        // The rows after the history, in the order `setup_dataframe` sorts
        // rows in, which the forecasts are in too.
        let mut future = (0..data.n).filter(|&i| data.ds[i] > end).collect_vec();
        future.sort_by_key(|&i| data.ds[i]);
        let future_data = PredictionData::new(future.iter().map(|&i| data.ds[i]).collect());
        let mut draws = Vec::new();
        for (name, model) in &self.regressor_predictors {
            let scale = &scales.regressors[name];
            let n = data.n;
            let x = data
                .x
                .entry(name.clone())
                .or_insert_with(|| vec![f64::NAN; n]);
            for (x, ds) in x.iter_mut().zip(&data.ds) {
                if x.is_nan() && *ds <= end {
                    let history = self.history.as_ref().ok_or(Error::MissingHistory)?;
                    // As in Prophet, a date that isn't in the history has no value.
                    let i = history.ds.binary_search(ds).map_err(|_| Error::NaNValue {
                        column: name.clone(),
                    })?;
                    *x = history.regressors[name][i] * scale.std + scale.mu;
                }
            }
            if future.is_empty() {
                continue;
            }
            // The draws come from `predictive_samples`, so the forecast needs
            // no intervals.
            let forecast = model.predict_with(Some(future_data.clone()), false)?;
            for (&i, &v) in future.iter().zip(&forecast.yhat.point) {
                x[i] = v;
            }
            if uncertainty {
                let (mut values, n_draws) = model.predictive_samples(future_data.clone())?;
                for v in &mut values {
                    *v = (*v - scale.mu) / scale.std;
                }
                draws.push(RegressorDraws {
                    name: name.clone(),
                    values,
                    n_draws,
                });
            }
        }
        Ok(draws)
    }

    /// Draw the changepoints of one sample of the trend: the fitted ones, then
    /// new ones between the end of the history and `t_max`, with deltas drawn
    /// at the scale of the fitted ones.
    ///
    /// Returns the changepoints and parameters to predict the sample's trend
    /// with.
    fn sample_changepoints(
        rng: &mut impl Rng,
        t_max: f64,
        changepoints_t: &[f64],
        params: &OptimizedParams,
    ) -> (Vec<f64>, OptimizedParams) {
        let deltas = &params.delta;

        let n_changes = if t_max > 1.0 {
            // Sample new changepoints from a Poisson process with rate n_cp on [1, T].
            let n_cp = changepoints_t.len() as i32;
            let lambda = n_cp as f64 * (t_max - 1.0);
            // Lambda should always be positive, so this should never fail.
            let dist = Poisson::new(lambda).expect("Valid Poisson distribution");
            rng.sample::<f64, _>(dist).round() as usize
        } else {
            0
        };
        let changepoints_t_new = if n_changes > 0 {
            let mut cp_t_new = (&mut *rng)
                .sample_iter(
                    Uniform::new(0.0, t_max - 1.0).expect("t_max > 1.0, so the range is non-empty"),
                )
                .take(n_changes)
                .map(|x| x + 1.0)
                .collect_vec();
            cp_t_new.sort_unstable_by(|a, b| {
                a.partial_cmp(b)
                    .expect("uniform distribution should not sample NaNs")
            });
            cp_t_new
        } else {
            vec![]
        };

        // Get the empirical scale of the deltas, plus epsilon to avoid NaNs.
        let mut lambda = deltas.iter().map(|x| x.abs()).nanmean(false) + 1e-8;
        if lambda.is_nan() {
            lambda = 1e-8;
        }
        // Sample deltas from a Laplace distribution with location 0 and scale lambda.
        // Lambda should always be positive and non-NaN, checked above.
        let dist = Laplace::new(0.0, lambda).expect("Valid Laplace distribution");
        let deltas_new = rng.sample_iter(dist).take(n_changes);

        // Prepend the times and deltas from the history.
        let all_changepoints_t = changepoints_t
            .iter()
            .copied()
            .chain(changepoints_t_new)
            .collect_vec();
        // Only `k`, `m` and `delta` are used to predict the trend, so leave
        // out the rest rather than copying the fitted trend for every sample.
        let sample_params = OptimizedParams {
            delta: deltas.iter().copied().chain(deltas_new).collect_vec(),
            beta: vec![],
            trend: vec![],
            ..*params
        };
        (all_changepoints_t, sample_params)
    }
}

/// How many points to hold the samples of at once.
const BLOCK: usize = 1024;

/// Draws of the values of a regressor forecast by its own model, after the
/// history, standardized as the regressor is.
pub(super) struct RegressorDraws {
    name: String,
    /// The `d`th draw's value at the `r`th row after the history is at
    /// `d * n_rows + r`.
    values: Vec<f64>,
    n_draws: usize,
}

impl RegressorDraws {
    /// The number of rows after the history.
    fn n_rows(&self) -> usize {
        self.values.len() / self.n_draws
    }

    /// The `s`th draw, wrapping around.
    fn draw(&self, s: usize) -> &[f64] {
        let n_rows = self.n_rows();
        &self.values[(s % self.n_draws) * n_rows..][..n_rows]
    }
}

/// The coefficients of the features in a component: `beta` where `mask` is
/// set, times `scale`.
fn coefficients(mask: &[i32], beta: &[f64], scale: f64) -> Vec<f64> {
    mask.iter()
        .zip(beta)
        .map(|(&m, b)| f64::from(m) * b * scale)
        .collect()
}

/// Set `out` to the features at `rows` of `x`, a column per feature,
/// weighted by `coef`.
fn weighted_sum(x: &[Vec<f64>], coef: &[f64], rows: &[usize], out: &mut [f64]) {
    out.fill(0.0);
    for (column, &c) in x.iter().zip(coef) {
        if c != 0.0 {
            for (o, &i) in out.iter_mut().zip(rows) {
                *o += c * column[i];
            }
        }
    }
}

/// The lower and upper percentiles of the samples at each point in turn,
/// interpolating linearly between the two closest ranks like numpy's default.
///
/// Neighbouring points have similar samples, so the last point's bounds,
/// moved by the change in the point prediction, give pivots that split off
/// each tail in one pass. Only the tails then need a selection. If a pivot
/// leaves too few samples in its tail, the bound is selected from all the
/// samples instead, so the result is always exact.
struct Bounds {
    lower_pct: f64,
    upper_pct: f64,
    /// The last point's prediction and bounds.
    last: Option<(f64, f64, f64)>,
    below: Vec<f64>,
    above: Vec<f64>,
}

impl Bounds {
    fn new(lower_pct: f64, upper_pct: f64) -> Self {
        assert!((0.0..=100.0).contains(&lower_pct) && lower_pct <= upper_pct && upper_pct <= 100.0);
        Self {
            lower_pct,
            upper_pct,
            last: None,
            below: Vec::new(),
            above: Vec::new(),
        }
    }

    /// The bounds of `samples`, the samples at a point predicted as `point`.
    ///
    /// Reorders `samples`.
    fn next(&mut self, samples: &mut [f64], point: f64) -> (f64, f64) {
        let n = samples.len();
        assert!(n > 0);
        let lower_rank = self.lower_pct / 100.0 * (n - 1) as f64;
        let upper_rank = self.upper_pct / 100.0 * (n - 1) as f64;
        // How many of the smallest and largest samples hold the two ranks
        // each bound interpolates between.
        let n_below = lower_rank as usize + 2;
        let n_above = n - upper_rank as usize;
        let bounds = match self.last {
            // With big tails a selection from everything is as cheap.
            Some((last_point, lower, upper)) if 4 * (n_below + n_above) <= n => {
                let shift = point - last_point;
                let margin = 0.1 * (upper - lower);
                let (pivot_lo, pivot_hi) = (lower + shift + margin, upper + shift - margin);
                self.below.resize(n + 1, 0.0);
                self.above.resize(n + 1, 0.0);
                let (mut nb, mut na) = (0, 0);
                // Branchless, so it doesn't matter which side samples fall.
                for &x in samples.iter() {
                    self.below[nb] = x;
                    nb += usize::from(x <= pivot_lo);
                    self.above[na] = x;
                    na += usize::from(x >= pivot_hi);
                }
                let lower = if nb >= n_below {
                    at_rank(&mut self.below[..nb], lower_rank)
                } else {
                    at_rank(samples, lower_rank)
                };
                let upper = if na >= n_above {
                    at_rank(&mut self.above[..na], upper_rank - (n - na) as f64)
                } else {
                    at_rank(samples, upper_rank)
                };
                (lower, upper)
            }
            _ => (at_rank(samples, lower_rank), at_rank(samples, upper_rank)),
        };
        self.last = Some((point, bounds.0, bounds.1));
        bounds
    }
}

/// The value at fractional `rank` in `samples`, interpolating linearly
/// between the two closest ranks.
///
/// Reorders `samples`: a selection is cheaper than sorting them.
fn at_rank(samples: &mut [f64], rank: f64) -> f64 {
    let lrank = rank.floor();
    let (_, &mut lo, above) = samples.select_nth_unstable_by(lrank as usize, |a, b| {
        a.partial_cmp(b).expect("found NaN in sample")
    });
    let d = rank - lrank;
    if d == 0.0 {
        return lo;
    }
    let hi = above.iter().copied().fold(f64::INFINITY, f64::min);
    lo + (hi - lo) * d
}

#[cfg(test)]
mod test {
    use std::f64::consts::TAU;

    use augurs_testing::{assert_all_close, assert_approx_eq};
    use itertools::Itertools;
    use rand::{rngs::SmallRng, RngExt, SeedableRng};

    use crate::{
        optimizer::{mock_optimizer::MockOptimizer, OptimizedParams, Samples},
        testdata::{daily_univariate_ts, train_test_splitn},
        IncludeHistory, NativeOptimizer, Prophet, ProphetOptions, TrainingData,
    };

    /// With MCMC draws, each component's interval is computed once for each
    /// distinct row of its features. Check them against the percentiles of
    /// each draw's component, with more distinct rows than fit in a block.
    #[test]
    fn component_intervals_at_distinct_rows() {
        // 15 days of 5-minute data, with daily and weekly seasonality: the
        // features repeat every week, so 2016 rows are distinct.
        let n = 15 * 288;
        let ds = (0..n).map(|i| 1_700_000_000 + 300 * i as i64).collect_vec();
        let y = (0..n)
            .map(|i| {
                let day = i as f64 / 288.0;
                10.0 + day / 7.0 + (day * TAU).sin() + 0.5 * (day / 7.0 * TAU).cos()
            })
            .collect_vec();
        let opts = ProphetOptions {
            uncertainty_samples: 20,
            ..Default::default()
        };
        let mut prophet = Prophet::new(opts, NativeOptimizer::new());
        prophet
            .fit(TrainingData::new(ds, y).unwrap(), Default::default())
            .unwrap();
        let params = prophet.optimized.clone().unwrap();
        let mut rng = SmallRng::seed_from_u64(1);
        let betas = (0..20)
            .map(|_| {
                params
                    .beta
                    .iter()
                    .map(|b| b * (0.5 + rng.random::<f64>()))
                    .collect_vec()
            })
            .collect_vec();
        let per_draw = betas
            .iter()
            .map(|beta| {
                prophet.optimized = Some(OptimizedParams {
                    beta: beta.clone(),
                    ..params.clone()
                });
                prophet.predict_with(None, false).unwrap()
            })
            .collect_vec();
        prophet.optimized = Some(params.clone());
        prophet.samples = Some(Samples {
            k: vec![params.k; 20],
            m: vec![params.m; 20],
            sigma_obs: vec![params.sigma_obs; 20],
            delta: vec![params.delta.clone(); 20],
            beta: betas,
            divergences: 0,
            max_treedepth_hits: 0,
            rescued_chains: 0,
        });
        let predictions = prophet.predict(None).unwrap();
        for name in ["daily", "weekly"] {
            let interval = &predictions.seasonalities[name];
            let (lower, upper) = (
                interval.lower.as_ref().unwrap(),
                interval.upper.as_ref().unwrap(),
            );
            for i in 0..n {
                let mut values = per_draw
                    .iter()
                    .map(|p| p.seasonalities[name].point[i])
                    .collect_vec();
                values.sort_by(f64::total_cmp);
                // The 10th and 90th percentiles of 20 values, as numpy computes them.
                let at = |rank: f64| {
                    let lo = rank.floor() as usize;
                    values[lo] + (values[lo + 1] - values[lo]) * (rank - lo as f64)
                };
                assert_approx_eq!(lower[i], at(0.1 * 19.0), 1e-9);
                assert_approx_eq!(upper[i], at(0.9 * 19.0), 1e-9);
            }
        }
    }

    #[test]
    fn piecewise_linear() {
        let t = (0..11).map(f64::from).collect_vec();
        let m = 0.0;
        let k = 1.0;
        let deltas = vec![0.5];
        let changepoints_t = vec![5.0];
        let y = Prophet::<()>::piecewise_linear(&t, &deltas, k, m, &changepoints_t).collect_vec();
        let y_true = vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.5, 8.0, 9.5, 11.0, 12.5];
        assert_eq!(y, y_true);

        let y =
            Prophet::<()>::piecewise_linear(&t[8..], &deltas, k, m, &changepoints_t).collect_vec();
        assert_eq!(y, y_true[8..]);

        // This test isn't in the Python version but it's worth having one with multiple
        // changepoints.
        let deltas = vec![0.4, 0.5];
        let changepoints_t = vec![4.0, 8.0];
        let y = Prophet::<()>::piecewise_linear(&t, &deltas, k, m, &changepoints_t).collect_vec();
        let y_true = &[0.0, 1.0, 2.0, 3.0, 4.0, 5.4, 6.8, 8.2, 9.6, 11.5, 13.4];
        for (a, b) in y.iter().zip(y_true) {
            assert_approx_eq!(a, b);
        }

        // Neither the times nor the changepoints need to be in order.
        let t_shuffled = [9.0, 2.0, 10.0, 4.0, 0.0, 8.0, 5.0, 7.0, 1.0, 6.0, 3.0];
        let y = Prophet::<()>::piecewise_linear(&t_shuffled, &[0.5, 0.4], k, m, &[8.0, 4.0])
            .collect_vec();
        for (a, t) in y.iter().zip(t_shuffled) {
            assert_approx_eq!(a, y_true[t as usize]);
        }
    }

    #[test]
    fn bounds() {
        // numpy's default percentiles, from sorted samples.
        fn sorted_pct(samples: &[f64], pct: f64) -> f64 {
            let mut s = samples.to_vec();
            s.sort_by(f64::total_cmp);
            let rank = pct / 100.0 * (s.len() - 1) as f64;
            let lo = rank.floor() as usize;
            let hi = (lo + 1).min(s.len() - 1);
            s[lo] + (s[hi] - s[lo]) * (rank - rank.floor())
        }
        let samples = [3.0, -1.0, 7.5, 2.0, 2.0, 10.0, 0.5, 4.0];
        for (pct, expected) in [
            (0.0, -1.0),
            (2.5, -1.0 + 1.5 * 0.175),
            (50.0, 2.5),
            (97.5, 7.5 + 2.5 * 0.825),
            (100.0, 10.0),
        ] {
            assert_approx_eq!(
                super::at_rank(&mut samples.clone(), pct / 100.0 * 7.0),
                expected
            );
            assert_approx_eq!(sorted_pct(&samples, pct), expected);
        }

        // Like the samples at consecutive points: their centre drifts and
        // their spread grows. Some have ties, and a jump the point prediction
        // misses makes the pivots fail.
        let mut rng = SmallRng::seed_from_u64(0);
        for (lower, upper) in [
            (2.5, 97.5),
            (10.0, 90.0),
            (25.0, 75.0),
            (0.0, 100.0),
            (0.1, 99.9),
        ] {
            for n in [1, 7, 500] {
                let mut bounds = super::Bounds::new(lower, upper);
                for j in 0..200 {
                    let point = 50.0 * (j as f64 / 20.0).sin();
                    let jump = if j >= 150 { 1000.0 } else { 0.0 };
                    let spread = 1.0 + j as f64 / 50.0;
                    let mut samples = (0..n)
                        .map(|_| point + jump + spread * (rng.random::<f64>() - 0.5))
                        .collect_vec();
                    if j % 3 == 0 {
                        samples.iter_mut().for_each(|x| *x = x.round());
                    }
                    let expected = (sorted_pct(&samples, lower), sorted_pct(&samples, upper));
                    assert_eq!(
                        bounds.next(&mut samples, point),
                        expected,
                        "{lower} {upper} {n} {j}"
                    );
                }
            }
        }
    }

    #[test]
    fn piecewise_logistic() {
        let t = (0..11).map(f64::from).collect_vec();
        let cap = vec![10.0; 11];
        let m = 0.0;
        let k = 1.0;
        let deltas = vec![0.5];
        let changepoints_t = vec![5.0];
        let y = Prophet::<()>::piecewise_logistic(&t, &cap, &deltas, k, m, &changepoints_t)
            .collect_vec();
        let y_true = &[
            5.000000, 7.310586, 8.807971, 9.525741, 9.820138, 9.933071, 9.984988, 9.996646,
            9.999252, 9.999833, 9.999963,
        ];
        for (a, b) in y.iter().zip(y_true) {
            assert_approx_eq!(a, b);
        }

        let y =
            Prophet::<()>::piecewise_logistic(&t[8..], &cap[8..], &deltas, k, m, &changepoints_t)
                .collect_vec();
        for (a, b) in y.iter().zip(&y_true[8..]) {
            assert_approx_eq!(a, b);
        }

        // This test isn't in the Python version but it's worth having one with multiple
        // changepoints.
        let deltas = vec![0.4, 0.5];
        let changepoints_t = vec![4.0, 8.0];
        let y = Prophet::<()>::piecewise_logistic(&t, &cap, &deltas, k, m, &changepoints_t)
            .collect_vec();
        let y_true = &[
            5., 7.31058579, 8.80797078, 9.52574127, 9.8201379, 9.95503727, 9.98887464, 9.99725422,
            9.99932276, 9.9998987, 9.99998485,
        ];
        for (a, b) in y.iter().zip(y_true) {
            assert_approx_eq!(a, b);
        }

        // The times don't need to be in order.
        let t_shuffled = [9.0, 2.0, 10.0, 4.0, 0.0, 8.0, 5.0, 7.0, 1.0, 6.0, 3.0];
        let y =
            Prophet::<()>::piecewise_logistic(&t_shuffled, &cap, &deltas, k, m, &changepoints_t)
                .collect_vec();
        for (a, t) in y.iter().zip(t_shuffled) {
            assert_approx_eq!(a, y_true[t as usize]);
        }
    }

    #[test]
    fn flat_trend() {
        let t = (0..11).map(f64::from).collect_vec();
        let m = 0.5;
        let y = Prophet::<()>::flat_trend(&t, m).collect_vec();
        assert_all_close(&y, &[0.5; 11]);

        let y = Prophet::<()>::flat_trend(&t[8..], m).collect_vec();
        assert_all_close(&y, &[0.5; 3]);
    }

    /// This test is extracted from the `fit_predict` test of the Python Prophet
    /// library. Since we don't want to depend on an optimizer, this test patches the
    /// optimized parameters on the Prophet object and runs `predict`, ensuring we
    /// get sensible results.
    ///
    /// There is a similar test in `fit.rs` which ensures the data being sent to
    /// Stan is correct .
    #[test]
    fn predict_absmax() {
        let test_days = 30;
        let (train, test) = train_test_splitn(daily_univariate_ts(), test_days);
        let opts = ProphetOptions {
            scaling: crate::Scaling::AbsMax,
            ..Default::default()
        };
        let opt = MockOptimizer::new();
        let mut prophet = Prophet::new(opts, opt);
        prophet.fit(train.clone(), Default::default()).unwrap();

        // Override optimized params since we don't have a real optimizer.
        // These were obtained from the Python version.
        prophet.optimized = Some(OptimizedParams {
            k: -1.01136,
            m: 0.460947,
            sigma_obs: 0.0451108.try_into().unwrap(),
            beta: vec![
                0.0205064,
                -0.0129451,
                -0.0164735,
                -0.00275837,
                0.00333371,
                0.00599414,
            ],
            delta: vec![
                3.51708e-08,
                1.17925e-09,
                -2.91421e-09,
                2.06189e-01,
                9.06870e-01,
                4.49113e-01,
                1.94664e-03,
                -1.16088e-09,
                -5.75394e-08,
                -7.90284e-06,
                -6.74530e-01,
                -5.70814e-02,
                -4.91360e-08,
                -3.53111e-09,
                1.42645e-08,
                4.50809e-05,
                8.86286e-01,
                1.14535e+00,
                4.40539e-02,
                8.17306e-09,
                -1.57715e-07,
                -5.15430e-01,
                -3.15001e-01,
                1.14429e-08,
                -2.56863e-09,
            ],
            trend: vec![
                0.460947, 0.4566, 0.455151, 0.453703, 0.452254, 0.450805, 0.445009, 0.44356,
                0.442111, 0.440662, 0.436315, 0.434866, 0.433417, 0.431968, 0.430519, 0.426173,
                0.424724, 0.423275, 0.421826, 0.420377, 0.41603, 0.414581, 0.413132, 0.411683,
                0.410234, 0.405887, 0.404438, 0.402989, 0.40154, 0.400092, 0.395745, 0.394296,
                0.391398, 0.389949, 0.385602, 0.384153, 0.382704, 0.381255, 0.379806, 0.375459,
                0.374011, 0.372562, 0.371113, 0.369664, 0.365317, 0.363868, 0.362419, 0.36097,
                0.359521, 0.355174, 0.353725, 0.352276, 0.350827, 0.349378, 0.345032, 0.343583,
                0.342134, 0.340685, 0.339236, 0.334889, 0.33344, 0.331991, 0.330838, 0.329684,
                0.326223, 0.32507, 0.323916, 0.322763, 0.321609, 0.318149, 0.316995, 0.315841,
                0.314688, 0.313534, 0.30892, 0.307767, 0.306613, 0.30546, 0.305897, 0.306042,
                0.306188, 0.306334, 0.306479, 0.306916, 0.307062, 0.307208, 0.307354, 0.307499,
                0.307936, 0.308082, 0.308228, 0.308373, 0.308519, 0.310886, 0.311676, 0.312465,
                0.313254, 0.314043, 0.31641, 0.317199, 0.317989, 0.318778, 0.319567, 0.321934,
                0.322723, 0.323512, 0.324302, 0.325091, 0.327466, 0.328258, 0.32905, 0.329842,
                0.330634, 0.334594, 0.335386, 0.336177, 0.338553, 0.339345, 0.340137, 0.340929,
                0.341721, 0.344097, 0.344888, 0.34568, 0.346472, 0.347264, 0.34964, 0.350432,
                0.351224, 0.352808, 0.355183, 0.355975, 0.356767, 0.357559, 0.358351, 0.360727,
                0.361519, 0.362311, 0.363102, 0.363894, 0.36627, 0.367062, 0.367854, 0.368646,
                0.369438, 0.371813, 0.372605, 0.373397, 0.374189, 0.374981, 0.377357, 0.378941,
                0.379733, 0.380524, 0.3829, 0.384484, 0.385276, 0.386068, 0.388443, 0.389235,
                0.390027, 0.390819, 0.391611, 0.393987, 0.394779, 0.395571, 0.396362, 0.397154,
                0.400322, 0.401114, 0.400939, 0.400765, 0.400242, 0.400067, 0.399893, 0.399718,
                0.399544, 0.39902, 0.398846, 0.398671, 0.398497, 0.398322, 0.397799, 0.397624,
                0.39745, 0.397194, 0.396937, 0.395912, 0.395656, 0.3954, 0.395144, 0.394375,
                0.394119, 0.393862, 0.393606, 0.39335, 0.392581, 0.392325, 0.392069, 0.391812,
                0.391556, 0.390787, 0.390531, 0.390275, 0.390019, 0.389762, 0.388994, 0.388737,
                0.388481, 0.388225, 0.387968, 0.3872, 0.386943, 0.386687, 0.386431, 0.385406,
                0.38515, 0.384893, 0.384637, 0.384381, 0.383612, 0.383356, 0.3831, 0.382843,
                0.382587, 0.381818, 0.381562, 0.381306, 0.38105, 0.380793, 0.380025, 0.379768,
                0.379512, 0.379256, 0.379, 0.378231, 0.377975, 0.377718, 0.377462, 0.377206,
                0.376437, 0.376181, 0.375925, 0.375668, 0.375412, 0.374643, 0.374387, 0.374131,
                0.373875, 0.373619, 0.37285, 0.372594, 0.372338, 0.372081, 0.371825, 0.3708,
                0.370544, 0.370288, 0.370032, 0.369263, 0.369007, 0.370021, 0.371034, 0.372048,
                0.375088, 0.376102, 0.377116, 0.378129, 0.379143, 0.382183, 0.383197, 0.384211,
                0.385224, 0.386238, 0.389278, 0.390292, 0.391305, 0.39396, 0.396614, 0.404578,
                0.407232, 0.409887, 0.415196, 0.423159, 0.425813, 0.428468, 0.431122, 0.433777,
                0.44174, 0.444395, 0.447049, 0.449704, 0.452421, 0.460574, 0.463291, 0.466009,
                0.468727, 0.471444, 0.479597, 0.482314, 0.485032, 0.48775, 0.490467, 0.49862,
                0.501337, 0.504055, 0.506773, 0.50949, 0.517643, 0.520361, 0.523078, 0.525796,
                0.528513, 0.536666, 0.539384, 0.542101, 0.544819, 0.547536, 0.555689, 0.558407,
                0.561124, 0.563842, 0.566559, 0.57743, 0.580147, 0.582865, 0.585582, 0.593735,
                0.596453, 0.59917, 0.601888, 0.604605, 0.612758, 0.615476, 0.618193, 0.620911,
                0.623628, 0.631781, 0.63376, 0.635739, 0.637719, 0.639698, 0.645635, 0.647614,
                0.649593, 0.651572, 0.653552, 0.659489, 0.661468, 0.663447, 0.665426, 0.667406,
                0.673343, 0.674871, 0.676399, 0.677926, 0.679454, 0.684038, 0.685566, 0.687094,
                0.688621, 0.690149, 0.694733, 0.696261, 0.697788, 0.699316, 0.700844, 0.705428,
                0.706956, 0.708483, 0.710011, 0.711539, 0.716123, 0.71765, 0.719178, 0.720706,
                0.722234, 0.726818, 0.728345, 0.729873, 0.731401, 0.732929, 0.737512, 0.73904,
                0.740568, 0.743624, 0.748207, 0.749735, 0.751263, 0.752791, 0.754319, 0.758902,
                0.76043, 0.761958, 0.763486, 0.765014, 0.769597, 0.771125, 0.772653, 0.774181,
                0.775709, 0.780292, 0.78182, 0.784876, 0.786404, 0.790987, 0.792515, 0.795571,
                0.797098, 0.801682, 0.80321, 0.804738, 0.806265, 0.807793, 0.812377, 0.813905,
                0.815433, 0.81696, 0.818488, 0.8246, 0.826127, 0.827655, 0.829183, 0.833767,
                0.835295, 0.836822, 0.83835, 0.839878, 0.844462, 0.845989, 0.847517, 0.849045,
                0.850573, 0.855157, 0.856684, 0.858212, 0.85974, 0.861268, 0.867379, 0.868907,
                0.870435, 0.871963, 0.876546, 0.878074, 0.879602, 0.88113, 0.882658, 0.887241,
                0.888769, 0.890297, 0.891825, 0.893353, 0.897936, 0.899464, 0.900992, 0.90252,
                0.904048, 0.908631, 0.910159, 0.911687, 0.913215, 0.914743, 0.919326, 0.920854,
                0.922382, 0.92391, 0.925437, 0.930021, 0.931549, 0.933077, 0.934604, 0.936132,
                0.940716, 0.942244, 0.943772, 0.945299, 0.946827, 0.951411, 0.952939, 0.954466,
            ],
        });
        let future = prophet
            .make_future_dataframe((test_days as u32).try_into().unwrap(), IncludeHistory::No)
            .unwrap();
        let predictions = prophet.predict(future).unwrap();
        assert_eq!(predictions.yhat.point.len(), test_days);
        let rmse = (predictions
            .yhat
            .point
            .iter()
            .zip(&test.y)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            / test.y.len() as f64)
            .sqrt();
        assert_approx_eq!(rmse, 10.64, 1e-1);

        let lower = predictions.yhat.lower.as_ref().unwrap();
        let upper = predictions.yhat.upper.as_ref().unwrap();
        assert_eq!(lower.len(), predictions.yhat.point.len());
        for (lower_bound, point_estimate) in lower.iter().zip(&predictions.yhat.point) {
            assert!(
                lower_bound <= point_estimate,
                "Lower bound should be less than the point estimate"
            );
        }
        for (upper_bound, point_estimate) in upper.iter().zip(&predictions.yhat.point) {
            assert!(
                upper_bound >= point_estimate,
                "Upper bound should be greater than the point estimate"
            );
        }
    }

    #[test]
    fn intervals_are_exact_in_the_history() {
        let (train, _) = train_test_splitn(daily_univariate_ts(), 30);
        let n_train = train.ds.len();
        let opts = ProphetOptions {
            interval_width: 0.9.try_into().unwrap(),
            ..Default::default()
        };
        let mut prophet = Prophet::new(opts, NativeOptimizer::new());
        prophet.fit(train, Default::default()).unwrap();
        let future = prophet
            .make_future_dataframe(30.try_into().unwrap(), IncludeHistory::Yes)
            .unwrap();
        let p = prophet.predict(future).unwrap();
        let (lower, upper) = (p.yhat.lower.unwrap(), p.yhat.upper.unwrap());
        let (trend_lower, trend_upper) = (p.trend.lower.unwrap(), p.trend.upper.unwrap());

        // Every sample has the point trend in the history, so the interval of
        // `yhat` is the observation noise: 1.645 sigma either side.
        let noise = *prophet.optimized.as_ref().unwrap().sigma_obs
            * prophet.scales.as_ref().unwrap().y_scale
            * 1.6448536269514722;
        for i in 0..n_train {
            assert_eq!(trend_lower[i], p.trend.point[i]);
            assert_eq!(trend_upper[i], p.trend.point[i]);
            assert_approx_eq!(upper[i] - p.yhat.point[i], noise);
            assert_approx_eq!(p.yhat.point[i] - lower[i], noise);
        }
        // After it the bounds are sampled, and so is the trend. (The widths
        // are too noisy to compare with the history's: 30 days on, the trend
        // adds about as much width as sampling error removes.)
        for i in n_train..n_train + 30 {
            assert_ne!(upper[i] - p.yhat.point[i], noise);
            assert_ne!(p.yhat.point[i] - lower[i], noise);
        }
        let last = n_train + 29;
        assert!(trend_upper[last] > trend_lower[last]);
    }
}

pub(crate) mod options;
pub(crate) mod predict;
pub(crate) mod prep;

use std::{
    collections::{BTreeMap, HashSet},
    num::NonZeroU32,
    sync::Arc,
};

use itertools::{izip, Itertools};
use options::ProphetOptions;
use prep::{ComponentColumns, Modes, ProcessedData, Scales};

use crate::{
    forecaster::ProphetForecaster,
    optimizer::{InitialParams, OptimizeOpts, OptimizedParams, Optimizer, SampleOpts, Samples},
    Error, EstimationMode, FeatureMode, FeaturePrediction, GrowthType, IncludeHistory,
    IntervalWidth, PredictionData, Predictions, Regressor, Seasonality, TimestampSeconds,
    TrainingData,
};

/// The version of the format that models are serialized in. Models saved
/// by augurs 0.11.1, before it was recorded, read as version 0.
const FORMAT_VERSION: u32 = 1;

/// The Prophet time series forecasting model.
///
/// With the `serde` feature, a model (fitted or not) can be serialized and
/// deserialized, for example to store a fitted model and predict with it later.
/// The optimizer isn't serialized: deserializing uses `O::default()`. Models
/// serialized by a later version of augurs, in a format this one can't read,
/// are refused.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(bound(serialize = "", deserialize = "O: Default"))
)]
pub struct Prophet<O> {
    /// The version of the format the model was serialized in, if it was
    /// deserialized and not fit since, otherwise [`FORMAT_VERSION`].
    #[cfg_attr(
        feature = "serde",
        serde(default, deserialize_with = "known_format_version")
    )]
    format_version: u32,

    /// Options to be used for fitting.
    opts: ProphetOptions,

    /// Extra regressors.
    ///
    /// Ordered, like `seasonalities`, so that the feature columns come out in
    /// the same order however the model was built, including when it is
    /// deserialized; the fitted coefficients are matched to columns by position.
    regressors: BTreeMap<String, Regressor>,

    /// Custom seasonalities.
    seasonalities: BTreeMap<String, Seasonality>,

    /// The fitted models forecasting the regressors that have one; see
    /// [`Regressor::with_predictor`].
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "BTreeMap::is_empty")
    )]
    regressor_predictors: BTreeMap<String, Prophet<()>>,

    // TODO: move all of the below into a separate struct.
    // That way we minimize the number of fields in this struct
    // and the number of permutations of optional fields,
    // so it's harder to accidentally get into an invalid state.
    /// Scaling factors for the data.
    ///
    /// This is calculated during fitting, and is used to scale the data
    /// before fitting.
    scales: Option<Scales>,

    /// The changepoints for the model.
    changepoints: Option<Vec<TimestampSeconds>>,

    /// The time of the changepoints.
    changepoints_t: Option<Vec<f64>>,

    /// The modes of the components.
    #[cfg_attr(feature = "serde", serde(skip))]
    component_modes: Option<Modes>,

    /// The component columns used for training.
    ///
    /// Kept for [`Prophet::has_components`]; optional when deserializing so
    /// that models stored before it was can be loaded.
    #[cfg_attr(feature = "serde", serde(default))]
    train_component_columns: Option<ComponentColumns>,

    /// The names of the holidays that were seen in the training data.
    train_holiday_names: Option<HashSet<String>>,

    /// The optimizer to use.
    #[cfg_attr(feature = "serde", serde(skip))]
    optimizer: O,

    /// The processed training data.
    ///
    /// Used to predict when no data is given; optional when deserializing so
    /// that a stored model can leave it out.
    #[cfg_attr(feature = "serde", serde(default))]
    history: Option<ProcessedData>,

    /// The unique, sorted dates in the training data, used to make future dates.
    #[cfg_attr(feature = "serde", serde(default))]
    history_dates: Option<Vec<TimestampSeconds>>,

    /// The initial parameters passed to optimization.
    #[cfg_attr(feature = "serde", serde(skip))]
    init: Option<InitialParams>,

    /// The optimized model, if it has been fit; for a model fit with MCMC,
    /// the mean of the draws.
    optimized: Option<OptimizedParams>,

    /// The draws, if the model was fit with MCMC.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    samples: Option<Samples>,
}

// All public methods should live in this `impl` even if they call
// lots of functions in private modules, so that Rustdoc shows them
// all in a single block.
impl<O> Prophet<O> {
    /// Create a new Prophet model with the given options and optimizer.
    pub fn new(opts: ProphetOptions, optimizer: O) -> Self {
        Self {
            format_version: FORMAT_VERSION,
            opts,
            regressors: BTreeMap::new(),
            seasonalities: BTreeMap::new(),
            regressor_predictors: BTreeMap::new(),
            scales: None,
            changepoints: None,
            changepoints_t: None,
            component_modes: None,
            train_component_columns: None,
            train_holiday_names: None,
            optimizer,
            history: None,
            history_dates: None,
            init: None,
            optimized: None,
            samples: None,
        }
    }

    /// Add a custom seasonality to the model.
    pub fn add_seasonality(
        &mut self,
        name: String,
        seasonality: Seasonality,
    ) -> Result<&mut Self, Error> {
        if self.seasonalities.contains_key(&name) {
            return Err(Error::DuplicateSeasonality(name));
        }
        self.seasonalities.insert(name, seasonality);
        Ok(self)
    }

    /// Add a regressor to the model.
    pub fn add_regressor(&mut self, name: String, regressor: Regressor) -> &mut Self {
        self.regressors.insert(name, regressor);
        self
    }

    /// The names of the custom seasonalities added to the model.
    pub fn seasonality_names(&self) -> impl Iterator<Item = &str> {
        self.seasonalities.keys().map(String::as_str)
    }

    /// The names of the regressors added to the model, which training data
    /// must include, and prediction data too, apart from those forecast by
    /// their own model (see [`Regressor::with_predictor`]).
    pub fn regressor_names(&self) -> impl Iterator<Item = &str> {
        self.regressors.keys().map(String::as_str)
    }

    /// The names of the conditions that the model's conditional seasonalities
    /// use, which training and prediction data must include.
    pub fn condition_names(&self) -> impl Iterator<Item = &str> {
        self.seasonalities
            .values()
            .filter_map(|s| s.condition_name.as_deref())
    }

    /// Return `true` if the model has been fit, or `false` if not.
    pub fn is_fitted(&self) -> bool {
        self.optimized.is_some()
    }

    /// Whether the fitted model has components of the given mode, whose sum
    /// is [`Predictions::additive`] or [`Predictions::multiplicative`].
    ///
    /// Without any, that sum is zero; Prophet then lists its column after
    /// the others in a forecast.
    pub fn has_components(&self, mode: FeatureMode) -> bool {
        self.train_component_columns.as_ref().is_some_and(|cols| {
            match mode {
                FeatureMode::Additive => &cols.additive,
                FeatureMode::Multiplicative => &cols.multiplicative,
            }
            .contains(&1)
        })
    }

    /// The dates of the training data, sorted and each once, including those
    /// without a value, as in Prophet; `None` if the model hasn't been fit,
    /// or was loaded without its history.
    pub fn history_dates(&self) -> Option<&[TimestampSeconds]> {
        self.history_dates.as_deref()
    }

    /// The MCMC draws, if the model was fit with [`Prophet::fit_mcmc`].
    pub fn samples(&self) -> Option<&Samples> {
        self.samples.as_ref()
    }

    /// Predict using the Prophet model.
    ///
    /// # Errors
    ///
    /// Returns an error if the model has not been fit, or if `data` is `None`
    /// and the model has no training history (see [`Error::MissingHistory`]).
    pub fn predict(&self, data: impl Into<Option<PredictionData>>) -> Result<Predictions, Error> {
        self.predict_with(data.into(), self.opts.uncertainty_samples > 0)
    }

    /// Predict, with uncertainty intervals if `uncertainty` is set.
    pub(super) fn predict_with(
        &self,
        data: Option<PredictionData>,
        uncertainty: bool,
    ) -> Result<Predictions, Error> {
        let Self {
            optimized: Some(params),
            changepoints_t: Some(changepoints_t),
            scales: Some(scales),
            ..
        } = self
        else {
            return Err(Error::ModelNotFit);
        };
        let has_holidays = self
            .train_holiday_names
            .as_ref()
            .is_some_and(|h| !h.is_empty());
        if self.format_version == 0 && has_holidays {
            return Err(Error::OutdatedHolidays);
        }
        let (df, regressor_draws) = match data {
            Some(mut data) => {
                let regressor_draws = self.predict_regressors(&mut data, scales, uncertainty)?;
                (self.setup_prediction_data(data, scales)?, regressor_draws)
            }
            None => (self.history.clone().ok_or(Error::MissingHistory)?, vec![]),
        };

        let mut trend = self.predict_trend(
            &df.t,
            &df.cap_scaled,
            &df.floor,
            changepoints_t,
            params,
            scales.y_scale,
        )?;
        let features = self.make_all_features(&df)?;
        let mut seasonal_components = self.predict_features(&features, params, scales.y_scale)?;
        if let (Some(samples), true) = (&self.samples, uncertainty) {
            self.component_intervals(&features, samples, &mut seasonal_components, scales.y_scale);
        }

        let yhat_point = izip!(
            &trend.point,
            &seasonal_components.additive.point,
            &seasonal_components.multiplicative.point
        )
        .map(|(t, a, m)| t * (1.0 + m) + a)
        .collect();
        let mut yhat = FeaturePrediction {
            point: yhat_point,
            lower: None,
            upper: None,
        };

        if uncertainty {
            let draws = self.param_draws(params);
            let sim = predict::Simulation {
                df: &df,
                features: &features,
                draws: &draws,
                regressor_draws: &regressor_draws,
                changepoints_t,
                y_scale: scales.y_scale,
            };
            self.predict_uncertainty(&sim, &mut yhat, &mut trend)?;
        }

        Ok(Predictions {
            ds: df.ds,
            yhat,
            trend,
            cap: df.cap,
            floor: scales.logistic_floor.then_some(df.floor),
            additive: seasonal_components.additive,
            multiplicative: seasonal_components.multiplicative,
            holidays: seasonal_components.holidays,
            holidays_total: seasonal_components.holidays_total,
            extra_regressors_additive: seasonal_components.extra_regressors_additive,
            extra_regressors_multiplicative: seasonal_components.extra_regressors_multiplicative,
            seasonalities: seasonal_components.seasonalities,
            regressors: seasonal_components.regressors,
        })
    }

    /// Create dates to use for predictions.
    ///
    /// # Parameters
    ///
    /// - `horizon`: The number of days to predict forward.
    /// - `include_history`: Whether to include the historical dates in the
    ///   future dataframe.
    ///
    /// # Errors
    ///
    /// Returns an error if the model has not been fit, or has no training
    /// history (see [`Error::MissingHistory`]).
    pub fn make_future_dataframe(
        &self,
        horizon: NonZeroU32,
        include_history: IncludeHistory,
    ) -> Result<PredictionData, Error> {
        if !self.is_fitted() {
            return Err(Error::ModelNotFit);
        }
        let history_dates = self.history_dates.as_ref().ok_or(Error::MissingHistory)?;
        let freq = Self::infer_freq(history_dates)?;
        let last_date = *history_dates.last().ok_or(Error::NotEnoughData)?;
        let n = (horizon.get() as u64 + 1) as TimestampSeconds;
        let dates = (last_date..last_date + n * freq)
            .step_by(freq as usize)
            .filter(|ds| *ds > last_date)
            .take(horizon.get() as usize);

        let ds = if include_history == IncludeHistory::Yes {
            history_dates.iter().copied().chain(dates).collect()
        } else {
            dates.collect()
        };
        Ok(PredictionData::new(ds))
    }

    /// Get a reference to the Prophet options.
    pub fn opts(&self) -> &ProphetOptions {
        &self.opts
    }

    /// Get a mutable reference to the Prophet options.
    pub fn opts_mut(&mut self) -> &mut ProphetOptions {
        &mut self.opts
    }

    /// Set the width of the uncertainty intervals.
    ///
    /// The interval width does not affect training, only predictions,
    /// so this can be called after fitting the model to obtain predictions
    /// with different levels of uncertainty.
    pub fn set_interval_width(&mut self, interval_width: IntervalWidth) {
        self.opts.interval_width = interval_width;
    }

    /// Prepare `data` to predict on.
    fn setup_prediction_data(
        &self,
        data: PredictionData,
        scales: &Scales,
    ) -> Result<ProcessedData, Error> {
        // As in Prophet, regressors forecast by their own models have been
        // filled in by now, and no regressor can have missing values.
        if let Some(column) = self.regressors.keys().find(|name| {
            data.x
                .get(*name)
                .is_some_and(|x| x.iter().any(|x| x.is_nan()))
        }) {
            return Err(Error::NaNValue {
                column: column.clone(),
            });
        }
        let data = TrainingData {
            n: data.n,
            ds: data.ds,
            y: vec![],
            cap: data.cap,
            floor: data.floor,
            seasonality_conditions: data.seasonality_conditions,
            x: data.x,
        };
        Ok(self.setup_dataframe(data, Some(scales.clone()))?.0)
    }

    fn infer_freq(history_dates: &[TimestampSeconds]) -> Result<TimestampSeconds, Error> {
        const INFER_N: usize = 5;
        let get_tried = || {
            history_dates
                .iter()
                .rev()
                .take(INFER_N)
                .copied()
                .collect_vec()
        };
        // Calculate diffs between the last 5 dates in the history, and
        // create a map from diffs to counts.
        let diff_counts = history_dates
            .iter()
            .rev()
            .take(INFER_N)
            .tuple_windows()
            .map(|(a, b)| a - b)
            .counts();
        // Find the max count, and return the corresponding diff, provided there
        // is exactly one diff with that count.
        let max = diff_counts
            .values()
            .copied()
            .max()
            .ok_or_else(|| Error::UnableToInferFrequency(get_tried()))?;
        diff_counts
            .into_iter()
            .filter(|(_, v)| *v == max)
            .map(|(k, _)| k)
            .exactly_one()
            .map_err(|_| Error::UnableToInferFrequency(get_tried()))
    }
}

impl<O> Prophet<O> {
    /// The model with its optimizer replaced by `f` of it.
    fn map_optimizer<P>(self, f: impl FnOnce(O) -> P) -> Prophet<P> {
        Prophet {
            optimizer: f(self.optimizer),
            format_version: self.format_version,
            opts: self.opts,
            regressors: self.regressors,
            regressor_predictors: self.regressor_predictors,
            optimized: self.optimized,
            samples: self.samples,
            changepoints: self.changepoints,
            changepoints_t: self.changepoints_t,
            init: self.init,
            scales: self.scales,
            history: self.history,
            history_dates: self.history_dates,
            seasonalities: self.seasonalities,
            component_modes: self.component_modes,
            train_holiday_names: self.train_holiday_names,
            train_component_columns: self.train_component_columns,
        }
    }
}

/// Refuses models serialized in a later format than this version reads.
#[cfg(feature = "serde")]
fn known_format_version<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<u32, D::Error> {
    let version = <u32 as serde::Deserialize>::deserialize(deserializer)?;
    if version > FORMAT_VERSION {
        return Err(serde::de::Error::custom(format!(
            "model was serialized in format {version} by a later version of augurs, \
             but this one reads up to format {FORMAT_VERSION}"
        )));
    }
    Ok(version)
}

impl<O: Optimizer + 'static> Prophet<O> {
    pub(crate) fn into_dyn_optimizer(self) -> Prophet<Arc<dyn Optimizer + 'static>> {
        self.map_optimizer(|o| Arc::new(o) as Arc<dyn Optimizer>)
    }

    /// Create a new `ProphetForecaster` from this Prophet model.
    ///
    /// This requires the data and optimize options to be provided and sets up
    /// a `ProphetForecaster` ready to be used with the `augurs_forecaster` crate.
    pub fn into_forecaster(
        self,
        data: TrainingData,
        optimize_opts: OptimizeOpts,
    ) -> ProphetForecaster {
        ProphetForecaster::new(self, data, optimize_opts)
    }
}

impl<O: Optimizer> Prophet<O> {
    /// Fit the Prophet model to some training data.
    pub fn fit(&mut self, data: TrainingData, mut opts: OptimizeOpts) -> Result<(), Error> {
        let regressor_data = self.regressor_predictor_data(&data)?;
        let preprocessed = self.preprocess(data)?;
        let regressor_predictors = self.fit_regressor_predictors(regressor_data, &opts)?;
        let init = preprocessed.calculate_initial_params(&self.opts)?;
        if opts.jacobian.is_none() {
            let use_jacobian = self.opts.estimation == EstimationMode::Map;
            opts.jacobian = Some(use_jacobian);
        }
        let optimized = match self.constant_fit(&preprocessed, &init) {
            Some(params) => params,
            None => self
                .optimizer
                .optimize(&init, &preprocessed.data, &opts)
                .map_err(|e| Error::OptimizationFailed(e.to_string()))?,
        };
        self.format_version = FORMAT_VERSION;
        self.optimized = Some(optimized);
        self.samples = None;
        self.fold_placeholder_delta();
        self.regressor_predictors = regressor_predictors;
        self.history = Some(preprocessed.history);
        self.history_dates = Some(preprocessed.history_dates);
        self.init = Some(init);
        Ok(())
    }

    /// Fit the Prophet model to some training data with MCMC sampling, like
    /// Prophet's `mcmc_samples` option, instead of optimizing it.
    ///
    /// Each chain starts from the same initial parameters as `fit` does.
    /// Predictions then use the mean of the draws for the trend and each
    /// component, and the draws for their uncertainty intervals.
    ///
    /// Prophet's `mcmc_samples=n` runs 4 chains of `n / 2` warmup and
    /// `n / 2` sampling iterations each: set [`SampleOpts::warmup`] and
    /// [`SampleOpts::samples`] to `n / 2` to do the same.
    pub fn fit_mcmc(&mut self, data: TrainingData, opts: SampleOpts) -> Result<(), Error> {
        let regressor_data = self.regressor_predictor_data(&data)?;
        let preprocessed = self.preprocess(data)?;
        let regressor_predictors =
            self.fit_regressor_predictors(regressor_data, &OptimizeOpts::default())?;
        let init = preprocessed.calculate_initial_params(&self.opts)?;
        let (optimized, samples) = match self.constant_fit(&preprocessed, &init) {
            // As in Prophet, a constant series isn't sampled either.
            Some(params) => (params, None),
            None => {
                let samples = self
                    .optimizer
                    .sample(&init, &preprocessed.data, &opts)
                    .map_err(|e| Error::OptimizationFailed(e.to_string()))?;
                let mean = samples.mean().ok_or_else(|| {
                    Error::OptimizationFailed("sampling produced no draws".to_string())
                })?;
                (mean, Some(samples))
            }
        };
        self.format_version = FORMAT_VERSION;
        self.optimized = Some(optimized);
        self.samples = samples;
        self.fold_placeholder_delta();
        self.regressor_predictors = regressor_predictors;
        self.history = Some(preprocessed.history);
        self.history_dates = Some(preprocessed.history_dates);
        self.init = Some(init);
        Ok(())
    }

    /// With no changepoints, folds the rate change at the placeholder
    /// changepoint, at the start of the history, into the base rate, for the
    /// fit and each draw, as Prophet does. Otherwise predictions would add
    /// rate changes as large as the placeholder's to the future trend.
    ///
    /// As in Prophet, this moves a logistic trend slightly, by `m * delta`
    /// in its exponent.
    fn fold_placeholder_delta(&mut self) {
        if !self.changepoints.as_ref().is_some_and(Vec::is_empty) {
            return;
        }
        let fold = |k: &mut f64, delta: &mut [f64]| {
            *k += delta.iter_mut().map(std::mem::take).sum::<f64>();
        };
        if let Some(params) = &mut self.optimized {
            fold(&mut params.k, &mut params.delta);
        }
        if let Some(samples) = &mut self.samples {
            for (k, delta) in samples.k.iter_mut().zip(&mut samples.delta) {
                fold(k, delta);
            }
        }
    }

    /// The data to fit each regressor's model to, for those that have
    /// [`Regressor::with_predictor`] options: all the regressor's training
    /// values, as in Prophet.
    ///
    /// A missing regressor is left for [`Prophet::preprocess`] to report.
    fn regressor_predictor_data(
        &self,
        data: &TrainingData,
    ) -> Result<Vec<(String, ProphetOptions, TrainingData)>, Error> {
        self.regressors
            .iter()
            .filter_map(|(name, regressor)| {
                let opts = regressor.predictor.as_deref()?;
                let x = data.x.get(name)?;
                Some(
                    TrainingData::new(data.ds.clone(), x.clone())
                        .map(|data| (name.clone(), opts.clone(), data)),
                )
            })
            .collect()
    }

    /// Fit the regressors' models, as Prophet does after checking the data.
    fn fit_regressor_predictors(
        &self,
        regressor_data: Vec<(String, ProphetOptions, TrainingData)>,
        opts: &OptimizeOpts,
    ) -> Result<BTreeMap<String, Prophet<()>>, Error> {
        let mut predictors = BTreeMap::new();
        for (name, predictor_opts, data) in regressor_data {
            // A `dyn` optimizer, so that the nested model's type is the same
            // whatever the model's.
            let optimizer: &dyn Optimizer = &self.optimizer;
            let mut model = Prophet::new(predictor_opts, optimizer);
            model.fit(data, opts.clone())?;
            predictors.insert(name, model.map_optimizer(|_| ()));
        }
        Ok(predictors)
    }

    /// Like the Python library, don't fit a constant series with linear or
    /// flat growth: the initial parameters already fit it exactly, and the
    /// likelihood is unbounded as `sigma_obs` goes to zero, so optimizers
    /// can fail. Returns the parameters to use for such a series.
    fn constant_fit(
        &self,
        preprocessed: &prep::Preprocessed,
        init: &InitialParams,
    ) -> Option<OptimizedParams> {
        let y = &preprocessed.data.y;
        let constant = y.windows(2).all(|w| w[0] == w[1]);
        (constant && matches!(self.opts.growth, GrowthType::Linear | GrowthType::Flat)).then(|| {
            OptimizedParams {
                k: init.k,
                m: init.m,
                sigma_obs: 1e-9.try_into().expect("1e-9 is positive and finite"),
                delta: init.delta.clone(),
                beta: init.beta.clone(),
                trend: preprocessed
                    .data
                    .t
                    .iter()
                    .map(|t| init.k * t + init.m)
                    .collect(),
            }
        })
    }
}

#[cfg(test)]
mod test_trend {
    use std::f64::consts::PI;

    use augurs_core::FloatIterExt;
    use augurs_testing::assert_approx_eq;
    use chrono::{NaiveDate, TimeDelta};
    use itertools::Itertools;

    use super::*;
    use crate::{
        optimizer::mock_optimizer::MockOptimizer,
        testdata::{daily_univariate_ts, train_test_split},
        GrowthType, IncludeHistory, Scaling, SeasonalityOption, TrainingData,
    };

    #[test]
    fn growth_init() {
        let mut data = daily_univariate_ts().head(468);
        let max = data.y.iter().copied().nanmax(true);
        data = data.with_cap(vec![max; 468]).unwrap();

        let mut opts = ProphetOptions::default();
        let mut prophet = Prophet::new(opts.clone(), MockOptimizer::new());
        let preprocessed = prophet.preprocess(data.clone()).unwrap();
        let init = preprocessed.calculate_initial_params(&opts).unwrap();
        assert_approx_eq!(init.k, 0.3055671);
        assert_approx_eq!(init.m, 0.5307511);

        opts.growth = GrowthType::Logistic;
        let mut prophet = Prophet::new(opts.clone(), MockOptimizer::new());
        let preprocessed = prophet.preprocess(data).unwrap();
        let init = preprocessed.calculate_initial_params(&opts).unwrap();
        assert_approx_eq!(init.k, 1.507925);
        assert_approx_eq!(init.m, -0.08167497);

        opts.growth = GrowthType::Flat;
        let init = preprocessed.calculate_initial_params(&opts).unwrap();
        assert_approx_eq!(init.k, 0.0);
        assert_approx_eq!(init.m, 0.49335657);
    }

    #[test]
    fn growth_init_minmax() {
        let mut data = daily_univariate_ts().head(468);
        let max = data.y.iter().copied().nanmax(true);
        data = data.with_cap(vec![max; 468]).unwrap();

        let mut opts = ProphetOptions {
            scaling: Scaling::MinMax,
            ..ProphetOptions::default()
        };
        let mut prophet = Prophet::new(opts.clone(), MockOptimizer::new());
        let preprocessed = prophet.preprocess(data.clone()).unwrap();
        let init = preprocessed.calculate_initial_params(&opts).unwrap();
        assert_approx_eq!(init.k, 0.4053406);
        assert_approx_eq!(init.m, 0.3775322);

        opts.growth = GrowthType::Logistic;
        let mut prophet = Prophet::new(opts.clone(), MockOptimizer::new());
        let preprocessed = prophet.preprocess(data).unwrap();
        let init = preprocessed.calculate_initial_params(&opts).unwrap();
        assert_approx_eq!(init.k, 1.782523);
        assert_approx_eq!(init.m, 0.280521);

        opts.growth = GrowthType::Flat;
        let init = preprocessed.calculate_initial_params(&opts).unwrap();
        assert_approx_eq!(init.k, 0.0);
        assert_approx_eq!(init.m, 0.32792770);
    }

    #[test]
    fn flat_growth_absmax() {
        let opts = ProphetOptions {
            growth: GrowthType::Flat,
            scaling: Scaling::AbsMax,
            ..ProphetOptions::default()
        };
        let mut prophet = Prophet::new(opts, MockOptimizer::new());
        let x = (0..50).map(|x| x as f64 * PI * 2.0 / 50.0);
        let y = x.map(|x| 30.0 + (x * 8.0).sin()).collect_vec();
        let ds = (0..50)
            .map(|x| {
                (NaiveDate::from_ymd_opt(2020, 1, 1).unwrap() + TimeDelta::days(x))
                    .and_hms_opt(0, 0, 0)
                    .unwrap()
                    .and_utc()
                    .timestamp() as TimestampSeconds
            })
            .collect_vec();
        let data = TrainingData::new(ds, y).unwrap();
        prophet.fit(data, Default::default()).unwrap();
        let future = prophet
            .make_future_dataframe(10.try_into().unwrap(), IncludeHistory::Yes)
            .unwrap();
        let _predictions = prophet.predict(future).unwrap();
    }

    #[test]
    fn get_changepoints() {
        let (data, _) = train_test_split(daily_univariate_ts(), 0.5);
        let optimizer = MockOptimizer::new();
        let mut prophet = Prophet::new(ProphetOptions::default(), optimizer);
        let preprocessed = prophet.preprocess(data).unwrap();
        let history = preprocessed.history;
        let changepoints_t = prophet.changepoints_t.as_ref().unwrap();
        assert_eq!(changepoints_t.len() as u32, prophet.opts.n_changepoints,);
        // Assert that the earliest changepoint is after the first point.
        assert!(changepoints_t.iter().copied().nanmin(true) > 0.0);
        // Assert that the changepoints are less than the 80th percentile of `t`.
        let cp_idx = (history.ds.len() as f64 * 0.8).ceil() as usize;
        assert!(changepoints_t.iter().copied().nanmax(true) <= history.t[cp_idx]);
        let expected = &[
            0.03504043, 0.06738544, 0.09433962, 0.12938005, 0.16442049, 0.1967655, 0.22371968,
            0.25606469, 0.28301887, 0.3180593, 0.35040431, 0.37735849, 0.41239892, 0.45013477,
            0.48247978, 0.51752022, 0.54447439, 0.57681941, 0.61185984, 0.64150943, 0.67924528,
            0.7115903, 0.74663073, 0.77358491, 0.80592992,
        ];
        for (a, b) in changepoints_t.iter().zip(expected) {
            assert_approx_eq!(a, b);
        }
    }

    #[test]
    fn get_changepoints_range() {
        let (data, _) = train_test_split(daily_univariate_ts(), 0.5);
        let opts = ProphetOptions {
            changepoint_range: 0.4.try_into().unwrap(),
            ..ProphetOptions::default()
        };
        let mut prophet = Prophet::new(opts, MockOptimizer::new());
        let preprocessed = prophet.preprocess(data).unwrap();
        let history = preprocessed.history;
        let changepoints_t = prophet.changepoints_t.as_ref().unwrap();
        assert_eq!(changepoints_t.len() as u32, prophet.opts.n_changepoints,);
        // Assert that the earliest changepoint is after the first point.
        assert!(changepoints_t.iter().copied().nanmin(true) > 0.0);
        // Assert that the changepoints are less than the 80th percentile of `t`.
        let cp_idx = (history.ds.len() as f64 * 0.4).ceil() as usize;
        assert!(changepoints_t.iter().copied().nanmax(true) <= history.t[cp_idx]);
        let expected = &[
            0.01617251, 0.03504043, 0.05121294, 0.06738544, 0.08355795, 0.09433962, 0.11051213,
            0.12938005, 0.14555256, 0.16172507, 0.17789757, 0.18867925, 0.20754717, 0.22371968,
            0.23989218, 0.25606469, 0.2722372, 0.28301887, 0.30188679, 0.3180593, 0.33423181,
            0.35040431, 0.36657682, 0.37735849, 0.393531,
        ];
        for (a, b) in changepoints_t.iter().zip(expected) {
            assert_approx_eq!(a, b);
        }
    }

    #[test]
    fn get_changepoints_window() {
        let (data, _) = train_test_split(daily_univariate_ts(), 0.5);
        let (start, end) = (data.ds[100], data.ds[200]);
        let opts = ProphetOptions {
            changepoint_window: Some((start, end)),
            ..ProphetOptions::default()
        };
        let mut prophet = Prophet::new(opts, MockOptimizer::new());
        prophet.preprocess(data.clone()).unwrap();
        // As in Prophet, evenly through the dates in the window, the first
        // of which isn't a changepoint and the last of which is.
        let changepoints = prophet.changepoints.as_ref().unwrap();
        assert_eq!(changepoints.len() as u32, prophet.opts.n_changepoints);
        assert!(changepoints.iter().all(|&t| start < t && t <= end));
        assert_eq!(changepoints.last(), Some(&end));

        let last = data.ds[data.len() - 1];
        for window in [(end, start), (last + 1, last + 2)] {
            let opts = ProphetOptions {
                changepoint_window: Some(window),
                ..ProphetOptions::default()
            };
            let mut prophet = Prophet::new(opts, MockOptimizer::new());
            let err = prophet.preprocess(data.clone()).unwrap_err();
            assert!(matches!(
                err,
                Error::InvalidChangepointWindow(..) | Error::ChangepointWindowOutsideData
            ));
        }
    }

    #[test]
    fn get_changepoints_rounds_half_to_even() {
        // Six dates in the window and 2 changepoints put the first at index
        // 2.5. Prophet's NumPy rounds it to 2, not 3.
        let (data, _) = train_test_split(daily_univariate_ts(), 0.5);
        let (start, end) = (data.ds[20], data.ds[25]);
        let opts = ProphetOptions {
            changepoint_window: Some((start, end)),
            n_changepoints: 2,
            ..ProphetOptions::default()
        };
        let mut prophet = Prophet::new(opts, MockOptimizer::new());
        prophet.preprocess(data.clone()).unwrap();
        assert_eq!(prophet.changepoints, Some(vec![data.ds[22], data.ds[25]]));
    }

    #[test]
    fn yearly_order_capped_by_spacing() {
        // Four years of monthly data: the closest dates are 28 days apart,
        // so at most 365.25 / 56 = 6 yearly harmonics are identifiable.
        let monthly: Vec<_> = (0..48)
            .map(|i| {
                NaiveDate::from_ymd_opt(2020 + i / 12, i as u32 % 12 + 1, 1)
                    .unwrap()
                    .and_hms_opt(0, 0, 0)
                    .unwrap()
                    .and_utc()
                    .timestamp()
            })
            .collect();
        // Dates 200 days apart can't identify a yearly cycle at all.
        let sparse: Vec<_> = (0..12).map(|i| i * 200 * 86_400).collect();
        for (ds, yearly, expected) in [
            (&monthly, SeasonalityOption::Auto, Some(6)),
            (&monthly, SeasonalityOption::Manual(true), Some(6)),
            (
                &monthly,
                SeasonalityOption::Fourier(10.try_into().unwrap()),
                Some(10),
            ),
            (&sparse, SeasonalityOption::Auto, None),
        ] {
            let y = (0..ds.len()).map(|i| i as f64).collect();
            let data = TrainingData::new(ds.clone(), y).unwrap();
            let opts = ProphetOptions {
                yearly_seasonality: yearly,
                ..ProphetOptions::default()
            };
            let mut prophet = Prophet::new(opts, MockOptimizer::new());
            prophet.preprocess(data).unwrap();
            let order = prophet
                .seasonalities
                .get("yearly")
                .map(|s| s.fourier_order.get());
            assert_eq!(order, expected);
        }
    }

    #[test]
    fn get_zero_changepoints() {
        let (data, _) = train_test_split(daily_univariate_ts(), 0.5);
        let opts = ProphetOptions {
            n_changepoints: 0,
            ..ProphetOptions::default()
        };
        let mut prophet = Prophet::new(opts, MockOptimizer::new());
        prophet.preprocess(data).unwrap();
        let changepoints_t = prophet.changepoints_t.as_ref().unwrap();
        assert_eq!(changepoints_t.len() as u32, 1);
        assert_eq!(changepoints_t[0], 0.0);
    }

    #[test]
    fn get_n_changepoints() {
        let data = daily_univariate_ts().head(20);
        let opts = ProphetOptions {
            n_changepoints: 15,
            ..ProphetOptions::default()
        };
        let mut prophet = Prophet::new(opts, MockOptimizer::new());
        prophet.preprocess(data).unwrap();
        let changepoints_t = prophet.changepoints_t.as_ref().unwrap();
        assert_eq!(prophet.opts.n_changepoints, 15);
        assert_eq!(changepoints_t.len() as u32, 15);
    }
}

#[cfg(test)]
mod test_seasonal {
    use augurs_testing::assert_approx_eq;

    use super::*;
    use crate::testdata::daily_univariate_ts;

    #[test]
    fn fourier_series_weekly() {
        let data = daily_univariate_ts();
        let mat =
            Prophet::<()>::fourier_series(&data.ds, 7.0.try_into().unwrap(), 3.try_into().unwrap());
        let expected = &[
            0.7818315, 0.6234898, 0.9749279, -0.2225209, 0.4338837, -0.9009689,
        ];
        assert_eq!(mat.len(), expected.len());
        let first = mat.iter().map(|row| row[0]);
        for (a, b) in first.zip(expected) {
            assert_approx_eq!(a, b);
        }
    }

    /// The features are accurate for high orders and dates far from the
    /// epoch, whether or not the period is a whole number of seconds.
    #[test]
    fn fourier_series_accuracy() {
        use std::f64::consts::TAU;
        let ds: Vec<TimestampSeconds> = (0..90 * 288).map(|i| 1_700_000_000 + i * 300).collect();
        let order = 50;
        let max_angle = *ds.last().unwrap() as f64 / 86400.0 * TAU;
        // With a whole number of seconds per period the angle is reduced
        // exactly, so order `k` is accurate to about `k` ulps. Otherwise it
        // inherits `k` times the rounding error of the unreduced angle,
        // as computing it directly would.
        /// The exact angle of order `k` at a date.
        type Angle = fn(i64, TimestampSeconds) -> f64;
        let cases: [(f64, Angle, f64); 2] = [
            (
                1.0,
                |k, ds| TAU * (k * ds).rem_euclid(86400) as f64 / 86400.0,
                8.0 * f64::EPSILON,
            ),
            (
                1.0 / 7.0,
                |k, ds| (ds as f64 / 86400.0 * 7.0 * TAU) * k as f64,
                8.0 * f64::EPSILON * 7.0 * max_angle,
            ),
        ];
        for (period, angle, tolerance) in cases {
            let mat = Prophet::<()>::fourier_series(
                &ds,
                period.try_into().unwrap(),
                order.try_into().unwrap(),
            );
            for (k, pair) in mat.chunks(2).enumerate() {
                let k = k as i64 + 1;
                let tolerance = k as f64 * tolerance;
                for (i, &ds) in ds.iter().enumerate() {
                    let angle = angle(k, ds);
                    assert!(
                        (pair[0][i] - angle.sin()).abs() < tolerance,
                        "period {period}, sin, order {k}, {i}"
                    );
                    assert!(
                        (pair[1][i] - angle.cos()).abs() < tolerance,
                        "period {period}, cos, order {k}, {i}"
                    );
                }
            }
        }
    }

    #[test]
    fn fourier_series_yearly() {
        let data = daily_univariate_ts();
        let mat = Prophet::<()>::fourier_series(
            &data.ds,
            365.25.try_into().unwrap(),
            3.try_into().unwrap(),
        );
        let expected = &[
            0.7006152, -0.7135393, -0.9998330, 0.01827656, 0.7262249, 0.6874572,
        ];
        assert_eq!(mat.len(), expected.len());
        let first = mat.iter().map(|row| row[0]);
        for (a, b) in first.zip(expected) {
            assert_approx_eq!(a, b);
        }
    }
}

#[cfg(test)]
mod test_custom_seasonal {
    use std::collections::HashMap;

    use chrono::NaiveDate;
    use itertools::Itertools;

    use crate::{
        optimizer::mock_optimizer::MockOptimizer,
        prophet::prep::{FeatureName, Features},
        testdata::daily_univariate_ts,
        FeatureMode, Holiday, HolidayOccurrence, ProphetOptions, Seasonality, SeasonalityOption,
    };

    use super::Prophet;

    #[test]
    fn custom_prior() {
        let holiday_dates = ["2017-01-02"]
            .iter()
            .map(|s| {
                HolidayOccurrence::for_day(
                    s.parse::<NaiveDate>()
                        .unwrap()
                        .and_hms_opt(0, 0, 0)
                        .unwrap()
                        .and_utc()
                        .timestamp(),
                )
            })
            .collect();

        let opts = ProphetOptions {
            holidays: [(
                "special day".to_string(),
                Holiday::new(holiday_dates).with_prior_scale(4.0.try_into().unwrap()),
            )]
            .into(),
            seasonality_mode: FeatureMode::Multiplicative,
            yearly_seasonality: SeasonalityOption::Manual(false),
            ..Default::default()
        };

        let data = daily_univariate_ts();
        let mut prophet = Prophet::new(opts, MockOptimizer::new());
        prophet
            .add_seasonality(
                "monthly".to_string(),
                Seasonality::new(30.0.try_into().unwrap(), 5.try_into().unwrap())
                    .with_prior_scale(2.0.try_into().unwrap())
                    .with_mode(FeatureMode::Additive),
            )
            .unwrap();
        prophet.fit(data, Default::default()).unwrap();
        prophet.predict(None).unwrap();

        assert_eq!(prophet.seasonalities["weekly"].mode, None);
        assert_eq!(
            prophet.seasonalities["monthly"].mode,
            Some(FeatureMode::Additive)
        );
        let Features {
            features,
            prior_scales,
            component_columns,
            ..
        } = prophet
            .make_all_features(prophet.history.as_ref().unwrap())
            .unwrap();

        assert_eq!(
            component_columns.seasonalities["monthly"]
                .iter()
                .sum::<i32>(),
            10
        );
        assert_eq!(
            component_columns.holidays["special day"]
                .iter()
                .sum::<i32>(),
            1
        );
        assert_eq!(
            component_columns.seasonalities["weekly"]
                .iter()
                .sum::<i32>(),
            6
        );
        assert_eq!(component_columns.additive.iter().sum::<i32>(), 10);
        assert_eq!(component_columns.multiplicative.iter().sum::<i32>(), 7);

        if features.names[0]
            == (FeatureName::Seasonality {
                name: "monthly".to_string(),
                _id: 1,
            })
        {
            assert_eq!(
                component_columns.seasonalities["monthly"],
                &[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
            );
            assert_eq!(
                component_columns.seasonalities["weekly"],
                &[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0],
            );
            let expected_prior_scales = [
                2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 10.0, 10.0, 10.0, 10.0, 10.0,
                10.0, 4.0,
            ]
            .map(|x| x.try_into().unwrap());
            assert_eq!(&prior_scales, &expected_prior_scales);
        } else {
            assert_eq!(
                component_columns.seasonalities["monthly"],
                &[0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
            );
            assert_eq!(
                component_columns.seasonalities["weekly"],
                &[1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            );
            let expected_prior_scales = [
                10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0,
                2.0, 4.0,
            ]
            .map(|x| x.try_into().unwrap());
            assert_eq!(&prior_scales, &expected_prior_scales);
        }
    }

    #[test]
    fn conditional_custom_seasonality() {
        // Set up data.
        let mut data = daily_univariate_ts();
        let condition_col = [[false; 255], [true; 255]].concat();
        let conditions =
            HashMap::from([("is_conditional_week".to_string(), condition_col.clone())]);
        data = data.with_seasonality_conditions(conditions).unwrap();

        // Set up Prophet model.
        let opts = ProphetOptions {
            yearly_seasonality: SeasonalityOption::Manual(false),
            weekly_seasonality: SeasonalityOption::Manual(false),
            ..Default::default()
        };
        let mut prophet = Prophet::new(opts, MockOptimizer::new());
        prophet
            .add_seasonality(
                "conditional_weekly".to_string(),
                Seasonality::new(7.0.try_into().unwrap(), 3.try_into().unwrap())
                    .with_prior_scale(2.0.try_into().unwrap())
                    .with_condition("is_conditional_week".to_string())
                    .with_mode(FeatureMode::Additive),
            )
            .unwrap()
            .add_seasonality(
                "normal_monthly".to_string(),
                Seasonality::new(30.5.try_into().unwrap(), 5.try_into().unwrap())
                    .with_prior_scale(2.0.try_into().unwrap())
                    .with_mode(FeatureMode::Additive),
            )
            .unwrap();

        prophet.fit(data, Default::default()).unwrap();
        prophet.predict(None).unwrap();

        let Features { features, .. } = prophet
            .make_all_features(prophet.history.as_ref().unwrap())
            .unwrap();
        let condition_features = features
            .names
            .iter()
            .zip(&features.data)
            .filter(|(name, _)| {
                matches!(name, FeatureName::Seasonality { name, .. } if name == "conditional_weekly")
            })
            .collect_vec();
        // Check that each of the condition features is zero everywhere except
        // where the condition column is true. (Sines can be zero there too,
        // at the start of each period.)
        for (name, condition_feature) in condition_features {
            assert_eq!(condition_col.len(), condition_feature.len());
            let is_cos = matches!(name, FeatureName::Seasonality { _id, .. } if _id % 2 == 0);
            for (cond, f) in condition_col.iter().zip(condition_feature) {
                if !cond {
                    assert_eq!(*f, 0.0);
                } else if is_cos {
                    // Cosines are never exactly zero at these dates.
                    assert_ne!(*f, 0.0);
                }
            }
        }
    }
}

#[cfg(test)]
mod test_holidays {
    use chrono::NaiveDate;

    use crate::{
        optimizer::mock_optimizer::MockOptimizer, testdata::daily_univariate_ts, Holiday,
        HolidayOccurrence, Prophet, ProphetOptions,
    };

    #[test]
    fn fit_predict_holiday() {
        let holiday_dates = ["2012-10-09", "2013-10-09"]
            .iter()
            .map(|s| {
                HolidayOccurrence::for_day(
                    s.parse::<NaiveDate>()
                        .unwrap()
                        .and_hms_opt(0, 0, 0)
                        .unwrap()
                        .and_utc()
                        .timestamp(),
                )
            })
            .collect();
        let opts = ProphetOptions {
            holidays: [("bens-bday".to_string(), Holiday::new(holiday_dates))].into(),
            ..Default::default()
        };
        let data = daily_univariate_ts();
        let mut prophet = Prophet::new(opts, MockOptimizer::new());
        prophet.fit(data, Default::default()).unwrap();
        let predictions = prophet.predict(None).unwrap();
        // With one holiday, the total is that holiday.
        assert_eq!(
            predictions.holidays_total.unwrap().point,
            predictions.holidays["bens-bday"].point
        );
    }
}

#[cfg(test)]
mod test_fit {
    use augurs_core::FloatIterExt;
    use augurs_testing::assert_all_close;
    use itertools::Itertools;

    use crate::{
        optimizer::{mock_optimizer::MockOptimizer, InitialParams},
        testdata::{daily_univariate_ts, train_test_splitn},
        Error, FeaturePrediction, GrowthType, NativeOptimizer, PredictionData, Prophet,
        ProphetOptions, Regressor, SampleOpts, SeasonalityOption, TimestampSeconds, TrainingData,
        TrendIndicator,
    };
    use itertools::izip;
    use std::collections::HashMap;

    /// This test is extracted from the `fit_predict` test of the Python Prophet
    /// library. Since we don't want to depend on an optimizer, this just ensures
    /// that we're correctly getting the data ready for Stan, by recording the data
    /// that's sent to the configured optimizer.
    ///
    /// There is a similar test in `predict.rs` which patches the returned
    /// optimized parameters and ensures predictions look sensible.
    #[test]
    fn fit_absmax() {
        let test_days = 30;
        let (train, _) = train_test_splitn(daily_univariate_ts(), test_days);
        let opts = ProphetOptions {
            scaling: crate::Scaling::AbsMax,
            ..Default::default()
        };
        let opt = MockOptimizer::new();
        let mut prophet = Prophet::new(opts, opt);
        prophet.fit(train.clone(), Default::default()).unwrap();
        // Make sure our optimizer was called correctly.
        let opt: &MockOptimizer = &prophet.optimizer;
        let call = opt.take_call().unwrap();
        assert_eq!(
            call.init,
            InitialParams {
                beta: vec![0.0; 6],
                delta: vec![0.0; 25],
                k: 0.29834791059280863,
                m: 0.5307510759405802,
                sigma_obs: 1.0.try_into().unwrap(),
            }
        );
        assert_eq!(call.data.T, 480);
        assert_eq!(call.data.S, 25);
        assert_eq!(call.data.K, 6);
        assert_eq!(*call.data.tau, 0.05);
        assert_eq!(call.data.trend_indicator, TrendIndicator::Linear);
        assert_eq!(call.data.y.iter().copied().nanmax(true), 1.0);
        assert_all_close(
            &call.data.y[0..5],
            &[0.530751, 0.472442, 0.430376, 0.444259, 0.458559],
        );
        assert_eq!(call.data.t.len(), train.y.len());
        assert_all_close(
            &call.data.t[0..5],
            &[0.0, 0.004298, 0.005731, 0.007163, 0.008596],
        );

        assert_eq!(call.data.cap.len(), train.y.len());
        assert_eq!(&call.data.cap, &[0.0; 480]);

        assert_eq!(
            &call.data.sigmas.iter().map(|x| **x).collect_vec(),
            &[10.0; 6]
        );
        assert_eq!(&call.data.s_a, &[1; 6]);
        assert_eq!(&call.data.s_m, &[0; 6]);
        assert_eq!(call.data.X.len(), 6 * 480);
        let first = &call.data.X[..6];
        assert_all_close(
            first,
            &[0.781831, 0.623490, 0.974928, -0.222521, 0.433884, -0.900969],
        );
    }

    /// Like the Python library, constant series with linear or flat growth
    /// are fit without calling the optimizer.
    #[test]
    fn fit_constant() {
        for growth in [GrowthType::Linear, GrowthType::Flat] {
            for value in [0.0, 5.0] {
                let n = 50;
                let ds = (0..n).map(|i| 1_700_000_000 + i * 86_400).collect();
                let train = TrainingData::new(ds, vec![value; n as usize]).unwrap();
                let opts = ProphetOptions {
                    growth,
                    ..Default::default()
                };
                let mut prophet = Prophet::new(opts, MockOptimizer::new());
                prophet.fit(train, Default::default()).unwrap();
                assert!(prophet.optimizer.take_call().is_none());
                let predictions = prophet.predict(None).unwrap();
                let expected = vec![value; n as usize];
                assert_all_close(&predictions.yhat.point, &expected);
                assert_all_close(&predictions.yhat.lower.unwrap(), &expected);
                assert_all_close(&predictions.yhat.upper.unwrap(), &expected);
            }
        }
    }

    /// MCMC gives about the same point predictions as optimizing, with
    /// intervals for the trend and components in the history too.
    #[test]
    fn fit_mcmc() {
        let (train, test) = train_test_splitn(daily_univariate_ts(), 30);
        let opts = ProphetOptions {
            uncertainty_samples: 200,
            ..Default::default()
        };
        let mut map = Prophet::new(opts.clone(), NativeOptimizer::new());
        map.fit(train.clone(), Default::default()).unwrap();
        let mut mcmc = Prophet::new(opts, NativeOptimizer::new());
        let sample_opts = SampleOpts {
            warmup: Some(100),
            samples: Some(100),
            seed: Some(1),
            ..Default::default()
        };
        mcmc.fit_mcmc(train.clone(), sample_opts).unwrap();
        let samples = mcmc.samples.as_ref().unwrap();
        assert_eq!(samples.len(), 400);
        // The yearly seasonality and the trend's offset are strongly
        // correlated in this series. Without whitening, about half of these
        // draws hit the maximum tree depth; with it, none do.
        assert!(
            samples.max_treedepth_hits < 20,
            "{} draws hit the maximum tree depth",
            samples.max_treedepth_hits
        );

        let data = PredictionData::new(train.ds.iter().chain(&test.ds).copied().collect());
        let expected = map.predict(data.clone()).unwrap();
        let p = mcmc.predict(data).unwrap();
        let range = train.y.iter().copied().nanmax(true) - train.y.iter().copied().nanmin(true);
        for (a, b) in p.yhat.point.iter().zip(&expected.yhat.point) {
            assert!((a - b).abs() < 0.02 * range, "{a} vs {b}");
        }
        let within = |f: &FeaturePrediction| {
            let (lower, upper) = (f.lower.as_ref().unwrap(), f.upper.as_ref().unwrap());
            izip!(lower, &f.point, upper).all(|(l, x, u)| l <= x && x <= u)
        };
        assert!(within(&p.yhat));
        assert!(within(&p.trend));
        assert!(within(&p.additive));
        assert!(p.seasonalities.values().all(within));
        // Unlike the optimized model's, the trend and components are
        // uncertain in the history.
        let width = |f: &FeaturePrediction, i: usize| {
            f.upper.as_ref().unwrap()[i] - f.lower.as_ref().unwrap()[i]
        };
        assert_eq!(width(&expected.trend, 100), 0.0);
        assert!(width(&p.trend, 100) > 0.0);
        assert!(width(&p.additive, 100) > 0.0);
        assert!(expected.additive.lower.is_none());

        // A constant series isn't sampled, as in Prophet.
        let constant = TrainingData::new(train.ds.clone(), vec![5.0; train.len()]).unwrap();
        let mut prophet = Prophet::new(Default::default(), NativeOptimizer::new());
        prophet.fit_mcmc(constant, SampleOpts::default()).unwrap();
        assert!(prophet.samples.is_none());
        assert_all_close(
            &prophet.predict(None).unwrap().yhat.point,
            &vec![5.0; train.len()],
        );
    }

    /// With a logistic trend and only additive features, `beta` is integrated
    /// out while sampling, so the chains mix: without that, about 95% of these
    /// draws hit the maximum tree depth. With this seed, one chain then settles
    /// in a poorer mode early in warmup, with a larger `sigma_obs`, and is
    /// moved to the best chain, so all the chains agree; unless chains aren't
    /// moved.
    #[test]
    fn fit_mcmc_logistic() {
        let train = daily_univariate_ts();
        let train = train.clone().with_cap(vec![80.0; train.len()]).unwrap();
        let opts = ProphetOptions {
            growth: GrowthType::Logistic,
            ..Default::default()
        };
        let sample_opts = SampleOpts {
            warmup: Some(150),
            samples: Some(50),
            seed: Some(1),
            ..Default::default()
        };
        // The lowest and highest of the chains' mean `sigma_obs`.
        let sigma_range = |sample_opts| {
            let mut mcmc = Prophet::new(opts.clone(), NativeOptimizer::new());
            mcmc.fit_mcmc(train.clone(), sample_opts).unwrap();
            let samples = mcmc.samples.unwrap();
            assert_eq!(samples.len(), 200);
            assert!(
                samples.max_treedepth_hits < 20,
                "{} draws hit the maximum tree depth",
                samples.max_treedepth_hits
            );
            let sigma: Vec<f64> = samples
                .sigma_obs
                .as_chunks::<50>()
                .0
                .iter()
                .map(|chain| chain.iter().map(|s| **s).sum::<f64>() / 50.0)
                .collect();
            (
                sigma.iter().copied().nanmin(true),
                sigma.iter().copied().nanmax(true),
            )
        };
        let (lo, hi) = sigma_range(sample_opts.clone());
        assert!(
            hi < 1.1 * lo,
            "the chains' mean sigma_obs differ: {lo} to {hi}"
        );
        // Without moving it, the chain stays in the poorer mode.
        let (lo, hi) = sigma_range(sample_opts.with_rescue_chains(false));
        assert!(
            hi > 1.1 * lo,
            "the chains' mean sigma_obs agree: {lo} to {hi}"
        );
    }

    /// Without features, a logistic trend has no `beta` to integrate out.
    #[test]
    fn fit_mcmc_logistic_trend_only() {
        let train = daily_univariate_ts();
        let train = train.clone().with_cap(vec![80.0; train.len()]).unwrap();
        let opts = ProphetOptions {
            growth: GrowthType::Logistic,
            yearly_seasonality: SeasonalityOption::Manual(false),
            weekly_seasonality: SeasonalityOption::Manual(false),
            daily_seasonality: SeasonalityOption::Manual(false),
            ..Default::default()
        };
        let mut mcmc = Prophet::new(opts, NativeOptimizer::new());
        let sample_opts = SampleOpts {
            warmup: Some(20),
            samples: Some(10),
            seed: Some(1),
            ..Default::default()
        };
        mcmc.fit_mcmc(train, sample_opts).unwrap();
        assert_eq!(mcmc.samples.as_ref().unwrap().len(), 40);
    }

    /// With no changepoints, the placeholder's rate change is folded into
    /// the base rate, as in Prophet, so only the draws' own rates make the
    /// future trend uncertain.
    #[test]
    fn fit_without_changepoints() {
        let day = 86_400;
        let y = (0..60).map(|i| 10.0 + 0.1 * i as f64 + 0.1 * (i as f64).sin());
        let train = TrainingData::new((0..60).map(|i| i * day).collect(), y.collect()).unwrap();
        let opts = ProphetOptions {
            n_changepoints: 0,
            weekly_seasonality: crate::SeasonalityOption::Manual(false),
            ..Default::default()
        };
        // With Newton's method, as Prophet uses for fewer than 100 points.
        let newton = crate::optimizer::OptimizeOpts {
            algorithm: Some(crate::optimizer::Algorithm::Newton),
            ..Default::default()
        };
        let mut map = Prophet::new(opts.clone(), NativeOptimizer::new());
        map.fit(train.clone(), newton).unwrap();
        assert_eq!(map.optimized.as_ref().unwrap().delta, vec![0.0]);

        let mut mcmc = Prophet::new(opts, NativeOptimizer::new());
        let sample_opts = SampleOpts {
            warmup: Some(100),
            samples: Some(100),
            seed: Some(1),
            ..Default::default()
        };
        mcmc.fit_mcmc(train, sample_opts).unwrap();
        assert!(mcmc
            .samples
            .as_ref()
            .unwrap()
            .delta
            .iter()
            .all(|d| d == &[0.0]));
        assert_eq!(mcmc.optimized.as_ref().unwrap().delta, vec![0.0]);
        // 120 days past the history, the draws' rates make the trend's
        // interval about 4.4 times as wide as at its end; adding changes
        // like the placeholder's made it 86 times as wide.
        let future = PredictionData::new((0..180).map(|i| i * day).collect());
        let trend = mcmc.predict(future).unwrap().trend;
        let width = |i: usize| trend.upper.as_ref().unwrap()[i] - trend.lower.as_ref().unwrap()[i];
        assert!(
            width(179) < 6.0 * width(59),
            "{} vs {}",
            width(179),
            width(59)
        );
    }

    // Regression test for https://github.com/grafana/augurs/issues/209.
    #[test]
    fn fit_with_nans() {
        let test_days = 30;
        let (mut train, _) = train_test_splitn(daily_univariate_ts(), test_days);
        train.y[10] = f64::NAN;
        let opt = MockOptimizer::new();
        let mut prophet = Prophet::new(Default::default(), opt);
        // Should not panic.
        prophet.fit(train.clone(), Default::default()).unwrap();
    }

    #[test]
    fn history_dates_include_missing_values() {
        let (mut train, _) = train_test_splitn(daily_univariate_ts(), 30);
        let n = train.len();
        train.y[n - 1] = f64::NAN;
        let mut prophet = Prophet::new(Default::default(), MockOptimizer::new());
        prophet.fit(train.clone(), Default::default()).unwrap();
        // As in Prophet, so a forecast starts after the last date given.
        let dates = prophet.history_dates().unwrap();
        assert_eq!(dates.len(), n);
        assert_eq!(dates.last(), train.ds.last());
    }

    #[test]
    fn regressor_totals() {
        let (train, _) = train_test_splitn(daily_univariate_ts(), 30);
        let wave = |period: f64| -> Vec<f64> {
            train
                .ds
                .iter()
                .map(|t| (*t as f64 / 86_400.0 / period).sin())
                .collect()
        };
        let regressors = HashMap::from([
            ("a".to_string(), wave(3.0)),
            ("b".to_string(), wave(11.0)),
            ("c".to_string(), wave(5.0)),
        ]);
        let data = train.clone().with_regressors(regressors).unwrap();
        let mut prophet = Prophet::new(Default::default(), NativeOptimizer::new());
        prophet
            .add_regressor("a".to_string(), Regressor::additive())
            .add_regressor("b".to_string(), Regressor::additive())
            .add_regressor("c".to_string(), Regressor::multiplicative());
        prophet.fit(data, Default::default()).unwrap();
        let p = prophet.predict(None).unwrap();
        // As in Prophet, each total is the sum of its mode's regressors.
        let sum = izip!(&p.regressors["a"].point, &p.regressors["b"].point)
            .map(|(a, b)| a + b)
            .collect_vec();
        assert_all_close(&p.extra_regressors_additive.unwrap().point, &sum);
        assert_all_close(
            &p.extra_regressors_multiplicative.unwrap().point,
            &p.regressors["c"].point,
        );
    }

    /// Data with a regressor `r` that's trending and noisy, so that its
    /// forecast is uncertain, and that `y` depends on.
    fn predictable_regressor() -> (TrainingData, Vec<TimestampSeconds>) {
        let (train, test) = train_test_splitn(daily_univariate_ts(), 30);
        let r = train
            .ds
            .iter()
            .map(|t| {
                let day = t / 86_400;
                // Uniform noise in [-0.5, 0.5).
                let noise = (day as u64).wrapping_mul(2_654_435_761) % 1000;
                (day as f64 / 7.0).sin() + day as f64 / 500.0 + noise as f64 / 1000.0 - 0.5
            })
            .collect_vec();
        let y = izip!(&train.y, &r).map(|(y, r)| y + 20.0 * r).collect();
        let train = TrainingData::new(train.ds, y)
            .unwrap()
            .with_regressors(HashMap::from([("r".to_string(), r)]))
            .unwrap();
        (train, test.ds)
    }

    #[test]
    fn regressor_predictor() {
        let (train, future) = predictable_regressor();
        let mut prophet = Prophet::new(Default::default(), NativeOptimizer::new());
        prophet.add_regressor(
            "r".to_string(),
            Regressor::additive().with_predictor(Default::default()),
        );
        prophet.fit(train.clone(), Default::default()).unwrap();
        let p = prophet
            .predict(PredictionData::new(future.clone()))
            .unwrap();

        // After the history, the regressor's values are its forecast: the
        // same model without the regressor's predictor, given the forecast,
        // predicts the same.
        let mut given = prophet.clone();
        let predictors = std::mem::take(&mut given.regressor_predictors);
        let forecast = predictors["r"]
            .predict(PredictionData::new(future.clone()))
            .unwrap()
            .yhat
            .point;
        let expected = given
            .predict(
                PredictionData::new(future.clone())
                    .with_regressors(HashMap::from([("r".to_string(), forecast)]))
                    .unwrap(),
            )
            .unwrap();
        assert_all_close(&p.yhat.point, &expected.yhat.point);
        // The forecast's uncertainty widens the intervals.
        let width = |p: &FeaturePrediction| {
            izip!(p.upper.as_ref().unwrap(), p.lower.as_ref().unwrap())
                .map(|(u, l)| u - l)
                .sum::<f64>()
        };
        assert!(width(&p.yhat) > 2.0 * width(&expected.yhat));

        // Whatever the order of the dates.
        let reversed = future.iter().rev().copied().collect_vec();
        let p_reversed = prophet.predict(PredictionData::new(reversed)).unwrap();
        assert_all_close(&p_reversed.yhat.point, &p.yhat.point);
        // Up to the end of the history, the values are the training data's.
        let p_history = prophet
            .predict(PredictionData::new(train.ds.clone()))
            .unwrap();
        let expected = prophet.predict(None).unwrap();
        assert_all_close(&p_history.yhat.point, &expected.yhat.point);
        // So a date in the history without training data has no value.
        assert!(matches!(
            prophet.predict(PredictionData::new(vec![train.ds[0] + 1])),
            Err(Error::NaNValue { column }) if column == "r"
        ));

        // Given values with gaps, the gaps are filled in the same way, and
        // values after the history are replaced.
        let ds = train.ds.iter().chain(&future).copied().collect_vec();
        let mut r = train.x["r"].clone();
        r[3] = f64::NAN;
        r.extend((0..future.len()).map(|i| if i % 2 == 0 { f64::NAN } else { 100.0 }));
        let gappy = PredictionData::new(ds.clone())
            .with_regressors(HashMap::from([("r".to_string(), r)]))
            .unwrap();
        let expected = prophet.predict(PredictionData::new(ds)).unwrap();
        assert_all_close(
            &prophet.predict(gappy.clone()).unwrap().yhat.point,
            &expected.yhat.point,
        );
        // Without a model to fill them in, gaps are an error.
        assert!(matches!(
            given.predict(gappy),
            Err(Error::NaNValue { column }) if column == "r"
        ));
    }
}

#[cfg(all(test, feature = "serde"))]
mod test_serde {
    use std::collections::HashMap;

    use augurs_testing::assert_all_close;

    use crate::{
        testdata::{daily_univariate_ts, train_test_splitn},
        Error, FeatureMode, Holiday, HolidayOccurrence, NativeOptimizer, PredictionData, Prophet,
        ProphetOptions, Regressor, Seasonality, TimestampSeconds,
    };

    // Several regressors and seasonalities, so that a model whose features
    // came out in a different order after deserializing would predict differently.
    fn regressors(ds: &[TimestampSeconds]) -> HashMap<String, Vec<f64>> {
        let day = |t: &TimestampSeconds| (t / 86_400) as f64;
        HashMap::from([
            (
                "a".to_string(),
                ds.iter().map(|t| (day(t) / 3.0).sin()).collect(),
            ),
            (
                "b".to_string(),
                ds.iter()
                    .map(|t| (day(t) % 7.0 == 0.0) as u8 as f64)
                    .collect(),
            ),
            (
                "c".to_string(),
                ds.iter().map(|t| (day(t) / 11.0).cos() * 5.0).collect(),
            ),
        ])
    }

    fn conditions(ds: &[TimestampSeconds]) -> HashMap<String, Vec<bool>> {
        HashMap::from([(
            "weekend".to_string(),
            ds.iter().map(|t| (t / 86_400 + 4) % 7 >= 5).collect(),
        )])
    }

    #[test]
    fn round_trip_predicts_the_same() {
        let (train, test) = train_test_splitn(daily_univariate_ts(), 30);
        let holiday = Holiday::new(
            train
                .ds
                .iter()
                .step_by(45)
                .map(|&d| HolidayOccurrence::for_day(d))
                .collect(),
        );
        let opts = ProphetOptions {
            holidays: [("h".to_string(), holiday)].into(),
            uncertainty_samples: 0,
            ..Default::default()
        };
        let mut prophet = Prophet::new(opts, NativeOptimizer::new());
        for name in ["a", "b", "c"] {
            prophet.add_regressor(name.to_string(), Regressor::additive());
        }
        prophet
            .add_seasonality(
                "monthly".to_string(),
                Seasonality::new(30.5.try_into().unwrap(), 5.try_into().unwrap()),
            )
            .unwrap()
            .add_seasonality(
                "weekend_daily".to_string(),
                Seasonality::new(1.0.try_into().unwrap(), 3.try_into().unwrap())
                    .with_condition("weekend".to_string()),
            )
            .unwrap();
        let train = train
            .clone()
            .with_regressors(regressors(&train.ds))
            .unwrap()
            .with_seasonality_conditions(conditions(&train.ds))
            .unwrap();
        prophet.fit(train, Default::default()).unwrap();

        let future = || {
            PredictionData::new(test.ds.clone())
                .with_regressors(regressors(&test.ds))
                .unwrap()
                .with_seasonality_conditions(conditions(&test.ds))
                .unwrap()
        };
        let expected = prophet.predict(future()).unwrap();

        let json = serde_json::to_value(&prophet).unwrap();
        let restored: Prophet<NativeOptimizer> = serde_json::from_value(json.clone()).unwrap();
        for mode in [FeatureMode::Additive, FeatureMode::Multiplicative] {
            assert_eq!(restored.has_components(mode), prophet.has_components(mode));
        }
        assert_all_close(
            &restored.predict(future()).unwrap().yhat.point,
            &expected.yhat.point,
        );
        assert_all_close(
            &restored.predict(None).unwrap().yhat.point,
            &prophet.predict(None).unwrap().yhat.point,
        );

        // A model stored without its history still predicts on given dates.
        let mut json = json;
        let fields = json.as_object_mut().unwrap();
        fields.remove("history");
        fields.remove("history_dates");
        let restored: Prophet<NativeOptimizer> = serde_json::from_value(json).unwrap();
        assert_all_close(
            &restored.predict(future()).unwrap().yhat.point,
            &expected.yhat.point,
        );
        assert!(matches!(restored.predict(None), Err(Error::MissingHistory)));
        assert!(matches!(
            restored.make_future_dataframe(1.try_into().unwrap(), crate::IncludeHistory::No),
            Err(Error::MissingHistory)
        ));
    }

    /// Models saved by augurs 0.11.1, before the format had a version,
    /// predict as they did then, unless they have holidays: their features
    /// now come in another order.
    #[test]
    fn load_0_11_1() {
        #[derive(serde::Deserialize)]
        struct Saved {
            model: Prophet<NativeOptimizer>,
            ds: Vec<TimestampSeconds>,
            yhat: Vec<f64>,
        }
        let load = |json| serde_json::from_str::<Saved>(json).unwrap();
        let saved = load(include_str!("../data/prophet-0.11.1.json"));
        let yhat = saved.model.predict(PredictionData::new(saved.ds)).unwrap();
        for (a, b) in yhat.yhat.point.iter().zip(&saved.yhat) {
            assert!((a - b).abs() < 1e-9 * b.abs().max(1.0), "{a} vs {b}");
        }
        let saved = load(include_str!("../data/prophet-0.11.1-holidays.json"));
        assert!(matches!(
            saved.model.predict(PredictionData::new(saved.ds)),
            Err(Error::OutdatedHolidays)
        ));

        // A later format is refused.
        let mut json = serde_json::to_value(Prophet::new(Default::default(), ())).unwrap();
        json["format_version"] = (super::FORMAT_VERSION + 1).into();
        let err = serde_json::from_value::<Prophet<()>>(json).unwrap_err();
        assert!(err.to_string().contains("later version of augurs"), "{err}");
    }

    #[test]
    fn round_trip_with_regressor_predictor() {
        let (train, test) = train_test_splitn(daily_univariate_ts(), 30);
        let mut prophet = Prophet::new(Default::default(), NativeOptimizer::new());
        prophet.add_regressor(
            "c".to_string(),
            Regressor::additive().with_predictor(Default::default()),
        );
        let x = regressors(&train.ds).remove("c").unwrap();
        let train = train
            .with_regressors(HashMap::from([("c".to_string(), x)]))
            .unwrap();
        prophet.fit(train, Default::default()).unwrap();
        let future = || PredictionData::new(test.ds.clone());
        let expected = prophet.predict(future()).unwrap();

        let json = serde_json::to_string(&prophet).unwrap();
        let restored: Prophet<NativeOptimizer> = serde_json::from_str(&json).unwrap();
        assert_all_close(
            &restored.predict(future()).unwrap().yhat.point,
            &expected.yhat.point,
        );
    }
}

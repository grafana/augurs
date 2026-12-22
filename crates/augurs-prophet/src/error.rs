use crate::TimestampSeconds;

/// Errors that can occur when using the Prophet forecasting algorithm.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The data provided had mismatched column lengths.
    #[error("Mismatched column lengths: {a_name} has length {a} but {b_name} has length {b}")]
    MismatchedLengths {
        /// The length of the first column.
        a: usize,
        /// The length of the second column.
        b: usize,
        /// The name of the first column.
        a_name: String,
        /// The name of the second column.
        b_name: String,
    },
    /// Not enough data was provided to fit the model.
    #[error("Not enough data")]
    NotEnoughData,
    /// Optimization failed for some reason.
    #[error("Optimization failed: {0}")]
    OptimizationFailed(String),
    /// An invalid interval width was passed.
    ///
    /// The interval width must be between 0.0 and 1.0.
    #[error("Invalid interval width: {0}; must be between 0.0 and 1.0")]
    InvalidIntervalWidth(f64),
    /// Too many data points were provided, overflowing an `i32`.
    #[error("Too many data points: {got}, max is {max}", got = .0, max = i32::MAX)]
    TooManyDataPoints(usize),
    /// The timestamps provided are constant.
    #[error("Timestamps are constant: {0}")]
    TimestampsAreConstant(TimestampSeconds),
    /// The same seasonality was added to the model twice.
    #[error("Attempted to add a seasonality with the same name: {0}")]
    DuplicateSeasonality(String),
    /// A column contained an infinite value.
    #[error("Found infinite value in column {column}")]
    InfiniteValue {
        /// The name of the column that contained an infinite value.
        column: String,
    },
    /// A column contained a NaN value.
    #[error("Found NaN value in column {column}")]
    NaNValue {
        /// The name of the column that contained a NaN value.
        column: String,
    },
    /// A regressor was added to the model but missing from the data.
    #[error("Missing regressor: {0}")]
    MissingRegressor(String),
    /// A seasonality in the model was marked as conditional but
    /// the condition column was missing from the data.
    #[error("Missing condition for seasonality: {0}")]
    MissingSeasonalityCondition(String),
    /// AbsMax scaling failed because the min and max were the same.
    #[error("AbsMax scaling failed because the min and max were the same")]
    AbsMaxScalingFailed,
    /// The `cap` column for logistic growth was missing.
    #[error("Missing cap for logistic growth")]
    MissingCap,
    /// The `floor` column for logistic growth was missing.
    #[error("Missing floor for logistic growth")]
    MissingFloor,
    /// The cap was not always greater than the floor.
    #[error("Cap is not greater than floor (which defaults to 0)")]
    CapNotGreaterThanFloor,
    /// One or more of the provided changepoints were out
    /// of the range of the training data.
    #[error("Changepoints must fall within training data")]
    ChangepointsOutOfRange,
    /// The changepoint range was greater than 1.
    ///
    /// It is the proportion of the history in which changepoints are placed.
    #[error("Invalid changepoint range: {0}; must be greater than 0.0 and at most 1.0")]
    InvalidChangepointRange(f64),
    /// The changepoint window's start was not before its end.
    #[error("Changepoint window start ({0}) must be before its end ({1})")]
    InvalidChangepointWindow(TimestampSeconds, TimestampSeconds),
    /// No training data fell inside the changepoint window.
    #[error("Changepoint window must overlap the training data")]
    ChangepointWindowOutsideData,
    /// The Prophet model has not yet been fit.
    ///
    /// Fit the model first using [`Prophet::fit`](crate::Prophet::fit).
    #[error("Model has not been fit")]
    ModelNotFit,
    /// The model has no training history, so it can't predict without data
    /// or make future dates.
    ///
    /// This happens with a model deserialized without its history; pass the
    /// dates to predict on instead.
    #[error("Model has no training history; pass the data to predict on")]
    MissingHistory,
    /// The model was saved by augurs 0.11.1 with holidays, whose features
    /// now come in another order, so it can't predict.
    ///
    /// Fit the model again.
    #[error("Model was saved by augurs 0.11.1 with holidays, whose features now come in another order; fit it again")]
    OutdatedHolidays,
    /// It was not possible to infer the frequency of the dates.
    ///
    /// This can happen if the dates are not evenly spaced, and
    /// there is no frequency that appears more often than others.
    #[error("Unable to infer frequency from dates: {0:?}")]
    UnableToInferFrequency(Vec<TimestampSeconds>),
}

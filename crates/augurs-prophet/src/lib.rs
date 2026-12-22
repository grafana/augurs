#![doc = include_str!("../README.md")]

/// Implements a builder method for each field of an options struct, which
/// sets the field and returns the struct, so options can be built without a
/// struct literal (and so the struct can be `#[non_exhaustive]`). A field of
/// type `Option<T>` takes a `T`.
macro_rules! setters {
    ($ty:ty { $($setter:ident($field:ident: $arg:ty)),* $(,)? }) => {
        impl $ty {
            $(
                #[doc = concat!("Sets [`", stringify!($field), "`](Self::", stringify!($field), ").")]
                pub fn $setter(mut self, $field: $arg) -> Self {
                    self.$field = $field.into();
                    self
                }
            )*
        }
    };
}

mod data;
mod error;
mod features;
pub mod forecaster;
mod native;
mod nuts;
// Export the optimizer module so that users can implement their own
// optimizers.
pub mod optimizer;
mod positive_float;
mod prophet;
#[cfg(test)]
mod testdata;

#[cfg(feature = "cmdstan")]
pub mod cmdstan;
#[cfg(feature = "wasmstan-min")]
pub mod wasmstan;

/// A timestamp represented as seconds since the epoch.
pub type TimestampSeconds = i64;

// Re-export everything at the root so that users don't have to
// navigate the module hierarchy.
pub use data::{PredictionData, TrainingData};
pub use error::Error;
pub use features::{FeatureMode, Holiday, HolidayOccurrence, Regressor, Seasonality, Standardize};
pub use native::NativeOptimizer;
pub use optimizer::{Algorithm, Optimizer, SampleOpts, Samples, TrendIndicator};
pub use positive_float::{PositiveFloat, TryFromFloatError};
pub use prophet::{
    options::{
        EstimationMode, GrowthType, IntervalWidth, OptProphetOptions, ProphetOptions, Scaling,
        SeasonalityOption,
    },
    predict::{FeaturePrediction, IncludeHistory, Predictions},
    Prophet,
};

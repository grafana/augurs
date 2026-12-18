//! Python bindings for the augurs time series framework.
//!
//! These bindings are intended to be used from Python, and are not useful from Rust.
//! The documentation here is useful for understanding the Python API, however.
//!
//! See the crate README for information on Python API usage and installation.

use numpy::{PyArray1, ToPyArray};
use pyo3::prelude::*;

/// On x86_64 Linux with glibc, Rust allocations in this extension use mimalloc
/// rather than the system allocator. glibc's allocator returns freed memory at
/// the top of the heap to the OS once it exceeds a threshold, so a loop of
/// model fits, each allocating and freeing a few megabytes, page faults the
/// same memory back in on every fit: about a fifth of the time of a long
/// Prophet fit. mimalloc keeps that memory for reuse.
#[cfg(all(target_os = "linux", target_env = "gnu", target_arch = "x86_64"))]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

pub mod clustering;
mod distance;
pub mod dtw;
pub mod ets;
pub mod mstl;
pub mod prophet;
pub mod seasons;
pub mod trend;

/// Forecasts produced by augurs models.
#[derive(Debug, Clone)]
#[pyclass(from_py_object)]
pub struct Forecast {
    inner: augurs_core::Forecast,
}

impl From<augurs_core::Forecast> for Forecast {
    fn from(inner: augurs_core::Forecast) -> Self {
        Self { inner }
    }
}

impl From<Forecast> for augurs_core::Forecast {
    fn from(forecast: Forecast) -> Self {
        forecast.inner
    }
}

#[pymethods]
impl Forecast {
    #[new]
    #[pyo3(signature = (point, level=None, lower=None, upper=None))]
    fn new(
        py: Python<'_>,
        point: Py<PyArray1<f64>>,
        level: Option<f64>,
        lower: Option<Py<PyArray1<f64>>>,
        upper: Option<Py<PyArray1<f64>>>,
    ) -> pyo3::PyResult<Self> {
        Ok(Self {
            inner: augurs_core::Forecast {
                point: point.extract(py)?,
                intervals: level
                    .zip(lower)
                    .zip(upper)
                    .map(|((level, lower), upper)| {
                        Ok::<_, PyErr>(augurs_core::ForecastIntervals {
                            level,
                            lower: lower.extract(py)?,
                            upper: upper.extract(py)?,
                        })
                    })
                    .transpose()?,
            },
        })
    }

    fn __repr__(&self) -> String {
        let intervals = self.inner.intervals.as_ref();
        format!(
            "Forecast(point={:?}, level={:?}, lower={:?}, upper={:?})",
            self.inner.point,
            intervals.map(|x| x.level),
            intervals.map(|x| &x.lower),
            intervals.map(|x| &x.upper)
        )
    }

    /// Get the point forecast.
    fn point(&self, py: Python<'_>) -> Py<PyArray1<f64>> {
        // Use `to_pyarray` to allocate a new array on the Python heap.
        // We could also use `into_pyarray` to construct the
        // numpy arrays in the Rust heap; let's see which ends up being
        // faster and more convenient.
        self.inner.point.to_pyarray(py).into()
    }

    /// Get the lower prediction interval.
    fn lower(&self, py: Python<'_>) -> Option<Py<PyArray1<f64>>> {
        self.inner
            .intervals
            .as_ref()
            .map(|x| x.lower.to_pyarray(py).into())
    }

    /// Get the upper prediction interval.
    fn upper(&self, py: Python<'_>) -> Option<Py<PyArray1<f64>>> {
        self.inner
            .intervals
            .as_ref()
            .map(|x| x.upper.to_pyarray(py).into())
    }
}

/// Python bindings for the augurs time series framework.
#[pymodule]
fn augurs(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    // pyo3_log::init();
    m.add_class::<ets::AutoETS>()?;
    m.add_class::<mstl::MSTL>()?;
    m.add_class::<Forecast>()?;
    m.add_class::<clustering::Dbscan>()?;
    m.add_class::<distance::DistanceMatrix>()?;
    m.add_class::<dtw::Dtw>()?;
    m.add_function(wrap_pyfunction!(seasons::seasonalities, m)?)?;
    m.add_class::<prophet::Prophet>()?;
    m.add_function(wrap_pyfunction!(prophet::optimize_prophet, m)?)?;
    Ok(())
}

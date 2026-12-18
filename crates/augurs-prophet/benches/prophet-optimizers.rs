//! Compare the time taken to fit Prophet with each optimizer.
//!
//! The wasmstan optimizer is only benchmarked if the `wasmstan` feature is enabled,
//! and the cmdstan optimizer only if the `cmdstan` feature is enabled and the
//! `PROPHET_STAN_MODEL` environment variable points to a compiled Prophet Stan
//! model (such as the one downloaded by `just download-prophet-stan-model`, or
//! the one installed with the Python `prophet` package).

use std::fs;

use augurs_prophet::{
    FeatureMode, GrowthType, NativeOptimizer, Optimizer, Prophet, ProphetOptions, TimestampSeconds,
    TrainingData,
};
use criterion::{criterion_group, criterion_main, BatchSize, BenchmarkId, Criterion};

/// The daily data used in the Python Prophet tests (510 points).
fn daily() -> (Vec<TimestampSeconds>, Vec<f64>) {
    let csv = fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/data/daily_univariate_ts.csv"
    ))
    .unwrap();
    let (ds, y): (Vec<TimestampSeconds>, Vec<f64>) = csv
        .lines()
        .skip(1)
        .map(|line| {
            let (ds, y) = line.split_once(',').unwrap();
            let date = chrono::NaiveDate::parse_from_str(ds, "%Y-%m-%d").unwrap();
            let ds = date.and_hms_opt(0, 0, 0).unwrap().and_utc().timestamp();
            (ds, y.parse::<f64>().unwrap())
        })
        .unzip();
    (ds, y)
}

/// 30 days of 5 minutely data with daily and weekly seasonality (8640 points),
/// like a typical Grafana metric.
fn five_minutely() -> TrainingData {
    let n = 30 * 24 * 12;
    let start = 1_700_000_000;
    let mut state: u64 = 42;
    let ds = (0..n).map(|i| start + i as i64 * 300).collect();
    let y = (0..n)
        .map(|i| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let noise = (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5;
            let day = i as f64 / 288.0;
            100.0
                + 0.5 * day
                + 20.0 * (day * std::f64::consts::TAU).sin()
                + 5.0 * (day / 7.0 * std::f64::consts::TAU).sin()
                + 4.0 * noise
        })
        .collect();
    TrainingData::new(ds, y).unwrap()
}

fn cases() -> Vec<(&'static str, ProphetOptions, TrainingData)> {
    let (ds, y) = daily();
    let n = y.len();
    let daily = TrainingData::new(ds, y).unwrap();
    vec![
        ("linear", ProphetOptions::default(), daily.clone()),
        (
            "multiplicative",
            ProphetOptions {
                seasonality_mode: FeatureMode::Multiplicative,
                ..Default::default()
            },
            daily.clone(),
        ),
        (
            "logistic",
            ProphetOptions {
                growth: GrowthType::Logistic,
                ..Default::default()
            },
            daily.with_cap(vec![80.0; n]).unwrap(),
        ),
        ("linear-5m", ProphetOptions::default(), five_minutely()),
    ]
}

fn bench_optimizer<O: Optimizer + Clone>(c: &mut Criterion, name: &str, optimizer: O) {
    let mut group = c.benchmark_group("fit");
    for (case, opts, data) in cases() {
        let model = Prophet::new(opts, optimizer.clone());
        group.bench_function(BenchmarkId::new(case, name), |b| {
            b.iter_batched(
                || (model.clone(), data.clone()),
                |(mut model, data)| model.fit(data, Default::default()).unwrap(),
                BatchSize::SmallInput,
            );
        });
    }
    group.finish();
}

fn fit(c: &mut Criterion) {
    bench_optimizer(c, "native", NativeOptimizer::new());
    // Every fit after the first reuses the cached factorisation.
    bench_optimizer(c, "native-cached", NativeOptimizer::with_cache());
    #[cfg(feature = "wasmstan")]
    bench_optimizer(
        c,
        "wasmstan",
        augurs_prophet::wasmstan::WasmstanOptimizer::new(),
    );
    #[cfg(feature = "cmdstan")]
    if let Ok(path) = std::env::var("PROPHET_STAN_MODEL") {
        let optimizer = augurs_prophet::cmdstan::CmdstanOptimizer::with_prophet_path(path)
            .expect("PROPHET_STAN_MODEL should point to a Prophet Stan model")
            // The default 10ms poll interval would dominate the timings.
            .with_poll_interval(std::time::Duration::from_micros(100));
        bench_optimizer(c, "cmdstan", optimizer);
    }
}

criterion_group!(benches, fit);
criterion_main!(benches);

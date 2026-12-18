# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## `augurs` - [0.11.1](https://github.com/grafana/augurs/compare/augurs-v0.11.0...augurs-v0.11.1) - 2026-12-18

### Added
- *(prophet)* add a pure Rust NativeOptimizer and make it the default ([#606](https://github.com/grafana/augurs/pull/606))

## `augurs-prophet` - [0.11.1](https://github.com/grafana/augurs/compare/augurs-prophet-v0.11.0...augurs-prophet-v0.11.1) - 2026-12-18

### Added
- *(python)* add augurs.Prophet and serde for fitted Prophet models ([#607](https://github.com/grafana/augurs/pull/607))
- *(prophet)* add a pure Rust NativeOptimizer and make it the default ([#606](https://github.com/grafana/augurs/pull/606))

## `augurs` - [0.11.1](https://github.com/grafana/augurs/compare/augurs-v0.11.0...augurs-v0.11.1) - 2026-12-18

### Added
- *(prophet)* add a pure Rust NativeOptimizer and make it the default ([#606](https://github.com/grafana/augurs/pull/606))

## `augurs-prophet` - [0.11.1](https://github.com/grafana/augurs/compare/augurs-prophet-v0.11.0...augurs-prophet-v0.11.1) - 2026-12-18

### Added
- *(python)* add augurs.Prophet and serde for fitted Prophet models ([#607](https://github.com/grafana/augurs/pull/607))
- *(prophet)* add a pure Rust NativeOptimizer and make it the default ([#606](https://github.com/grafana/augurs/pull/606))

## `augurs-seasons` - [0.11.0](https://github.com/grafana/augurs/compare/augurs-seasons-v0.10.3...augurs-seasons-v0.11.0) - 2026-12-17

### Other
- update Cargo.toml dependencies

## `augurs-prophet` - [0.11.0](https://github.com/grafana/augurs/compare/augurs-prophet-v0.10.3...augurs-prophet-v0.11.0) - 2026-12-17

### Fixed
- *(deps)* migrate to rand 0.10 ([#593](https://github.com/grafana/augurs/pull/593))

## `augurs-outlier` - [0.11.0](https://github.com/grafana/augurs/compare/augurs-outlier-v0.10.3...augurs-outlier-v0.11.0) - 2026-12-17

### Fixed
- *(deps)* migrate to rand 0.10 ([#593](https://github.com/grafana/augurs/pull/593))

## `augurs-forecaster` - [0.11.0](https://github.com/grafana/augurs/compare/augurs-forecaster-v0.10.3...augurs-forecaster-v0.11.0) - 2026-12-17

### Other
- update Cargo.toml dependencies

## `augurs-ets` - [0.11.0](https://github.com/grafana/augurs/compare/augurs-ets-v0.10.3...augurs-ets-v0.11.0) - 2026-12-17

### Fixed
- *(deps)* migrate to rand 0.10 ([#593](https://github.com/grafana/augurs/pull/593))

## `augurs-changepoint` - [0.11.0](https://github.com/grafana/augurs/compare/augurs-changepoint-v0.10.3...augurs-changepoint-v0.11.0) - 2026-12-17

### Fixed
- *(deps)* migrate to rand 0.10 ([#593](https://github.com/grafana/augurs/pull/593))

### Other
- *(changepoint)* [**breaking**] document importing priors via augurs_changepoint::dist ([#597](https://github.com/grafana/augurs/pull/597))

## `augurs` - [0.10.3](https://github.com/grafana/augurs/compare/augurs-v0.10.2...augurs-v0.10.3) - 2026-10-27

### Other
- update Cargo.toml dependencies

## `augurs-seasons` - [0.10.3](https://github.com/grafana/augurs/compare/augurs-seasons-v0.10.2...augurs-seasons-v0.10.3) - 2026-10-27

### Other
- update Cargo.toml dependencies

## `augurs-prophet` - [0.10.3](https://github.com/grafana/augurs/compare/augurs-prophet-v0.10.2...augurs-prophet-v0.10.3) - 2026-10-27

### Fixed
- *(deps)* update zip to v9 ([#570](https://github.com/grafana/augurs/pull/570))
- *(security/augurs-prophet)* update wasmtime, wasmtime-wasi, wasmtime-wasi-io to v48 ([#539](https://github.com/grafana/augurs/pull/539))
- bump wasmtime to 42.0.2 and rollup to 4.62.3 for critical CVEs
- *(deps)* update rust crate zip to v8 ([#449](https://github.com/grafana/augurs/pull/449))

### Other
- fix new clippy 1.97 lints

## `augurs-outlier` - [0.10.3](https://github.com/grafana/augurs/compare/augurs-outlier-v0.10.2...augurs-outlier-v0.10.3) - 2026-10-27

### Other
- branchless and algorithmic wins in clustering, DTW and outlier hot loops ([#532](https://github.com/grafana/augurs/pull/532))

## `augurs-forecaster` - [0.10.3](https://github.com/grafana/augurs/compare/augurs-forecaster-v0.10.2...augurs-forecaster-v0.10.3) - 2026-10-27

### Fixed
- *(deps)* update zip to v9 ([#570](https://github.com/grafana/augurs/pull/570))
- *(transforms)* stabilise the forward Yeo-Johnson transform near lambda 0 and 2 ([#534](https://github.com/grafana/augurs/pull/534))
- *(transforms)* fix inverse Yeo-Johnson to faithfully invert the forward transform ([#528](https://github.com/grafana/augurs/pull/528))

## `augurs-ets` - [0.10.3](https://github.com/grafana/augurs/compare/augurs-ets-v0.10.2...augurs-ets-v0.10.3) - 2026-10-27

### Fixed
- *(deps)* update nalgebra to 0.35 and lstsq to 0.8 in augurs-ets ([#545](https://github.com/grafana/augurs/pull/545))

## `augurs-mstl` - [0.10.3](https://github.com/grafana/augurs/compare/augurs-mstl-v0.10.2...augurs-mstl-v0.10.3) - 2026-10-27

### Fixed
- *(deps)* update rust crate stlrs to 0.4.0 ([#488](https://github.com/grafana/augurs/pull/488))

## `augurs-dtw` - [0.10.3](https://github.com/grafana/augurs/compare/augurs-dtw-v0.10.2...augurs-dtw-v0.10.3) - 2026-10-27

### Other
- branchless and algorithmic wins in clustering, DTW and outlier hot loops ([#532](https://github.com/grafana/augurs/pull/532))

## `augurs-clustering` - [0.10.3](https://github.com/grafana/augurs/compare/augurs-clustering-v0.10.2...augurs-clustering-v0.10.3) - 2026-10-27

### Other
- branchless and algorithmic wins in clustering, DTW and outlier hot loops ([#532](https://github.com/grafana/augurs/pull/532))

## `augurs-changepoint` - [0.10.3](https://github.com/grafana/augurs/compare/augurs-changepoint-v0.10.2...augurs-changepoint-v0.10.3) - 2026-10-27

### Other
- update Cargo.toml dependencies

## `augurs-seasons` - [0.10.2](https://github.com/grafana/augurs/compare/augurs-seasons-v0.10.1...augurs-seasons-v0.10.2) - 2026-02-24

### Other
- update Cargo.toml dependencies

## `augurs-prophet` - [0.10.2](https://github.com/grafana/augurs/compare/augurs-prophet-v0.10.1...augurs-prophet-v0.10.2) - 2026-02-24

### Other
- bump wasmtime deps from 36 to 41 ([#446](https://github.com/grafana/augurs/pull/446))

## `augurs-outlier` - [0.10.2](https://github.com/grafana/augurs/compare/augurs-outlier-v0.10.1...augurs-outlier-v0.10.2) - 2026-02-24

### Fixed
- assert that data is rectangular in DBSCAN preprocessing ([#366](https://github.com/grafana/augurs/pull/366))

## `augurs-forecaster` - [0.10.2](https://github.com/grafana/augurs/compare/augurs-forecaster-v0.10.1...augurs-forecaster-v0.10.2) - 2026-02-24

### Other
- fix clippy lint for unnecessary parens ([#365](https://github.com/grafana/augurs/pull/365))

## `augurs-ets` - [0.10.2](https://github.com/grafana/augurs/compare/augurs-ets-v0.10.1...augurs-ets-v0.10.2) - 2026-02-24

### Other
- update Cargo.toml dependencies

## `augurs-mstl` - [0.10.2](https://github.com/grafana/augurs/compare/augurs-mstl-v0.10.1...augurs-mstl-v0.10.2) - 2026-02-24

### Other
- update Cargo.toml dependencies

## `augurs-dtw` - [0.10.2](https://github.com/grafana/augurs/compare/augurs-dtw-v0.10.1...augurs-dtw-v0.10.2) - 2026-02-24

### Other
- update Cargo.toml dependencies

## `augurs-clustering` - [0.10.2](https://github.com/grafana/augurs/compare/augurs-clustering-v0.10.1...augurs-clustering-v0.10.2) - 2026-02-24

### Other
- update Cargo.toml dependencies

## `augurs-changepoint` - [0.10.2](https://github.com/grafana/augurs/compare/augurs-changepoint-v0.10.1...augurs-changepoint-v0.10.2) - 2026-02-24

### Other
- update Cargo.toml dependencies

## `augurs-seasons` - [0.10.1](https://github.com/grafana/augurs/compare/augurs-seasons-v0.10.0...augurs-seasons-v0.10.1) - 2025-09-08

### Fixed
- fix clippy lints for Rust 1.88 ([#315](https://github.com/grafana/augurs/pull/315))

## `augurs-prophet` - [0.10.1](https://github.com/grafana/augurs/compare/augurs-prophet-v0.10.0...augurs-prophet-v0.10.1) - 2025-09-08

### Fixed
- fix clippy lints for Rust 1.88 ([#315](https://github.com/grafana/augurs/pull/315))
- *(prophet)* use holiday prior scale for regressors ([#305](https://github.com/grafana/augurs/pull/305))

### Other
- *(deps)* bump the rust-dependencies group across 1 directory with 10 updates ([#346](https://github.com/grafana/augurs/pull/346))

## `augurs-outlier` - [0.10.1](https://github.com/grafana/augurs/compare/augurs-outlier-v0.10.0...augurs-outlier-v0.10.1) - 2025-09-08

### Other
- allow dead code in outlier detector test to serve as example

## `augurs-ets` - [0.10.1](https://github.com/grafana/augurs/compare/augurs-ets-v0.10.0...augurs-ets-v0.10.1) - 2025-09-08

### Fixed
- fix clippy lints for Rust 1.88 ([#315](https://github.com/grafana/augurs/pull/315))

### Other
- *(deps)* bump the rust-dependencies group across 1 directory with 10 updates ([#346](https://github.com/grafana/augurs/pull/346))

## `augurs-mstl` - [0.10.1](https://github.com/grafana/augurs/compare/augurs-mstl-v0.10.0...augurs-mstl-v0.10.1) - 2025-09-08

### Other
- update Cargo.toml dependencies

## `augurs-dtw` - [0.10.1](https://github.com/grafana/augurs/compare/augurs-dtw-v0.10.0...augurs-dtw-v0.10.1) - 2025-09-08

### Fixed
- fix clippy lints for Rust 1.88 ([#315](https://github.com/grafana/augurs/pull/315))

## `augurs-clustering` - [0.10.1](https://github.com/grafana/augurs/compare/augurs-clustering-v0.10.0...augurs-clustering-v0.10.1) - 2025-09-08

### Other
- update Cargo.toml dependencies

## `augurs-changepoint` - [0.10.1](https://github.com/grafana/augurs/compare/augurs-changepoint-v0.10.0...augurs-changepoint-v0.10.1) - 2025-09-08

### Other
- update Cargo.toml dependencies

## [0.10.0](https://github.com/grafana/augurs/compare/augurs-v0.9.0...augurs-v0.10.0) - 2025-05-19

### `augurs-seasons`

No changes in this release.

### `augurs-prophet`

- Add JS bindings for Prophet make_future_dataframe ([#257](https://github.com/grafana/augurs/pull/257), by @shenxiangzhuang)
- *(deps)* bump zipfile to 3.x ([#286](https://github.com/grafana/augurs/pull/286))
- *(deps)* update ureq requirement from 2.10.1 to 3.0.0 ([#245](https://github.com/grafana/augurs/pull/245))
- *(deps)* bump wasmtime and wasmtime-wasi to 32 ([#289](https://github.com/grafana/augurs/pull/289))

### `augurs-outlier`

#### Added
- add setters for parameters ([#253](https://github.com/grafana/augurs/pull/253), by @shenxiangzhuang)

### `augurs-ets`

No changes in this release.

### `augurs-mstl`

No changes in this release.

### `augurs-dtw`

No changes in this release.

### `augurs-clustering`

No changes in this release.

### `augurs-changepoint`

No changes in this release.

## [0.9.0](https://github.com/grafana/augurs/compare/augurs-v0.8.1...augurs-v0.9.0) - 2025-01-14

### `augurs-changepoint`

No changes in this release.

### `augurs-clustering`

#### Changed
- *(clustering)* [**breaking**] use new DbscanCluster type instead of isize ([#233](https://github.com/grafana/augurs/pull/233))

This changes the return type of `DbscanClusterer::fit` from `Vec<isize>` to `Vec<DbscanCluster>`, which is a more self-explanatory type.
The ID of the first cluster is now `1` (instead of `0`), and the IDs of the subsequent clusters are incremented by `1`.

### `augurs-core`

#### Added
- exposed `FloatIterExt` with helper methods for calculating summary statistics on iterators over floats ([#227](https://github.com/grafana/augurs/pull/227))

### `augurs-dtw`

No changes in this release.

### `augurs-ets`

No changes in this release.

### `augurs-forecaster`

#### Added
- allow ignoring NaNs in power transforms ([#234](https://github.com/grafana/augurs/pull/234))
- add NaN handling to MinMaxScaler and StandardScaler ([#227](https://github.com/grafana/augurs/pull/227))

### `augurs-mstl`

No changes in this release.

### `augurs-outlier`

No changes in this release.

### `augurs-prophet`

No changes in this release.

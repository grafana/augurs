# Changepoint detection models

Changepoint detection of time series.

For now it is mostly just a wrapper around the [`changepoint`] crate, with
a common `Detector` trait to allow for more implementations in future.

## Example

```rust
use augurs::changepoint::{Detector, DefaultArgpcpDetector};

let data = [0.5, 1.0, 0.4, 0.8, 1.5, 0.9, 0.6, 25.3, 20.4, 27.3, 30.0];
let changepoints = DefaultArgpcpDetector::default().detect_changepoints(&data);
// 0 is always included. 6 is the index prior to the changepoint.
assert_eq!(changepoints, vec![0, 6]);
```

## Custom priors

Priors and kernels come from the [`rv`] crate, re-exported as
`augurs_changepoint::dist` and `augurs_changepoint::kernel`. Import them from
there rather than depending on `rv` directly: the `rv` version used by
[`changepoint`] changes between releases, and a prior from a different `rv`
version is a different type.

```rust
use augurs_changepoint::{dist::NormalGamma, Detector, NormalGammaDetector};

let prior = NormalGamma::new_unchecked(0.0, 1.0, 1.0, 1.0);
let mut detector = NormalGammaDetector::normal_gamma(250.0, prior);
let data = [0.5, 1.0, 0.4, 0.8, 1.5, 0.9, 0.6, 25.3, 20.4, 27.3, 30.0];
let changepoints = detector.detect_changepoints(&data);
assert_eq!(changepoints[0], 0);
```

## Credits

The bulk of the actual work is done by the [`changepoint`][changepoint] crate.

[changepoint]: https://crates.io/crates/changepoint
[`changepoint`]: https://crates.io/crates/changepoint
[`rv`]: https://crates.io/crates/rv

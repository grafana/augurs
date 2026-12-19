# Prophet: forecasting at scale

`augurs-prophet` contains an implementation of the [Prophet]
time series forecasting library.

**Caveats**

This crate has been tested fairly thoroughly but Prophet contains a lot of options - please [report any bugs][bugs] you find!

`Prophet::fit` finds the MLE or MAP estimate of the parameters, as Prophet does by default.
`Prophet::fit_mcmc` instead does full Bayesian inference with MCMC, like Prophet's `mcmc_samples`
option, so the intervals also cover uncertainty in the seasonalities and other components.
`NativeOptimizer` samples with a port of Stan's No-U-Turn sampler.

## Example

```rust
use augurs::prophet::{NativeOptimizer, Prophet, TrainingData};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let ds = vec![
        1704067200, 1704871384, 1705675569, 1706479753, 1707283938, 1708088123, 1708892307,
        1709696492, 1710500676, 1711304861, 1712109046, 1712913230, 1713717415,
    ];
    let y = vec![
        1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0,
    ];
    let data = TrainingData::new(ds, y.clone())?;

    let mut prophet = Prophet::new(Default::default(), NativeOptimizer::new());

    prophet.fit(data, Default::default())?;
    let predictions = prophet.predict(None)?;
    assert_eq!(predictions.yhat.point.len(), y.len());
    assert!(predictions.yhat.lower.is_some());
    assert!(predictions.yhat.upper.is_some());
    println!("Predicted values: {:#?}", predictions.yhat);
    Ok(())
}
```

## Optimizers

The original Prophet library uses [Stan] to fit the model, by finding the
parameters which maximize the model's (penalized) likelihood with Stan's L-BFGS
optimizer. `augurs-prophet` abstracts this behind the `Optimizer` trait, which
has several implementations.

### `NativeOptimizer` (recommended)

`NativeOptimizer` is written in pure Rust and is always available. Since the
Prophet model never changes, it computes the model's log density and gradient
directly rather than using Stan's automatic differentiation, then optimizes it
with a port of Stan's L-BFGS implementation, using the same line search,
default settings and convergence criteria. Stan's Newton optimizer is ported
too, for `Algorithm::Newton`.

It finds essentially the same optimum as Stan (see its docs for how closely
they agree), works on every target including WebAssembly, and fits models
roughly 10-100x faster than the Stan-based optimizers below (see the
`prophet-optimizers` benchmark).

### `wasmstan` (deprecated)

The `wasmstan` feature provides `WasmstanOptimizer`, which runs the Prophet
Stan model compiled to a [WASM component][WASM components] inside Wasmtime.
The component is built from the
[`components/cpp/prophet-wasmstan`][repo-dir] directory of the `augurs`
repository.

This is deprecated in favour of `NativeOptimizer`, which also samples, and will
be removed in a future release.

### `cmdstan` (deprecated)

The `cmdstan` feature provides `CmdstanOptimizer`, which runs a compiled
Prophet Stan model binary, passing data to and from it over the filesystem.
This mimics the approach taken by the Python library. See the `cmdstan`
module for details on how to obtain the model binary.

This is deprecated in favour of `NativeOptimizer`, which also samples, and will
be removed in a future release.

## Saving fitted models

With the `serde` feature, `Prophet` implements `Serialize` and `Deserialize`, so
a fitted model can be stored, for example as JSON with `serde_json`, and loaded
later to predict. The optimizer isn't stored: deserializing uses its `Default`.

## Credits

This implementation is based heavily on the original [Prophet] Python
package. Some changes have been made to make the APIs more idiomatic
Rust or to take advantage of the type system.

[bugs]: https://github.com/grafana/augurs/issues/new?labels=bug%2Cprophet
[Prophet]: https://facebook.github.io/prophet/
[Stan]: https://mc-stan.org/
[WASM components]: https://component-model.bytecodealliance.org/
[repo-dir]: https://github.com/grafana/augurs/tree/main/components/cpp/prophet-wasmstan

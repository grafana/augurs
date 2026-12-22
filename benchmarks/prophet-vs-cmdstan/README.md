# Prophet 1.6.0 with cmdstan against augurs #633

Run on 2026-12-21, on a 32-core Linux machine. It compares:
- prophet 1.6.0 with cmdstanpy 2.0.0, its default backend;
- augurs at 241b395 (#633, branch `perf/prophet`), with pyaugurs built in release mode, used two ways:
  - `augurs.Prophet`, which is all Rust;
  - prophet 1.6.0 with augurs as its backend (`m.stan_backend = augurs.ProphetBackend()`), which keeps Prophet's Python and uses augurs' optimizer and sampler.

## What it measures

- 20 series:
  - Prophet's 5 example datasets, read from [Prophet's examples](https://github.com/facebook/prophet/tree/v1.6.0/examples) at its 1.6.0 release;
  - augurs' daily example, `crates/augurs-prophet/data/daily_univariate_ts.csv`;
  - 6 synthetic series, from 1 day of 1-minute data to 90 days of 5-minute data (25,920 points);
  - 8 M4 hourly series, drawn with seed 0.
- 5 configurations:
  - default;
  - multiplicative, if y > 0;
  - logistic, with cap and floor 25% of the range beyond the data;
  - US holidays, for histories of at least 60 days;
  - MCMC with `mcmc_samples=300`, for series of at most 3,000 points, because cmdstan takes minutes on longer ones.
- For MCMC it also records each fit's divergent draws and draws at the maximum tree depth, as each sampler reports them, and arviz's minimum bulk ESS and maximum R-hat over `k`, `m`, `sigma_obs`, `delta` and `beta`. See [MCMC diagnostics](#mcmc-diagnostics).
- Fit and predict times are the median of 3 runs (1 for MCMC). Predictions cover the history and a horizon 30% as long, with Prophet's default 1,000 uncertainty samples.
- A gap is the largest difference from cmdstan's `yhat` over the horizon, as a percentage of y's range. The noise floor is cmdstan refitted on y × (1 + 1e-12 u), or run with another seed for MCMC.

## Results

Speedup against cmdstan, as a geometric mean over cases:

| config | cases | `augurs.Prophet` fit | its range | prophet + augurs backend, fit | `augurs.Prophet` predict |
|---|---:|---:|---|---:|---:|
| default | 20 | 72× | 26–323× | 13× | 20× |
| multiplicative | 19 | 22× | 7–121× | 8× | 19× |
| logistic | 20 | 12× | 5–35× | 6× | 79× |
| US holidays | 9 | 51× | 11–366× | 16× | 18× |
| MCMC 300 | 14 | 202× | 19–1251× | 171× | 16× |
| **all** | 82 | **41×** | 5–1251× | 15× | 26× |

- **Point forecasts:** this compares `yhat` only, not intervals: the largest difference from cmdstan's over the horizon, as a percentage of y's range. The noise floor is one cmdstan refit, on y × (1 + 1e-12 u), or with another seed for MCMC. `augurs.Prophet` is further from cmdstan than that refit in 40 of the 82 cases. `summ.py` counts a case as disagreeing when its gap is above 2 × the refit's gap + 0.5% of the range, and two cases are (see [All cases](#all-cases)). So on these series the point forecasts agree to within that tolerance, except for those two. Over 10 perturbations (`noise.py`), cmdstan moves its own forecast:
  - by 0.11–0.87% on M4 H32 with the default config, where augurs is at 0.82%;
  - by 0.55–11.1% on augurs' daily example with US holidays, where augurs is at 2.56%.
- **MCMC covers linear trends only.** Every MCMC case uses the default model, so these results say nothing about logistic posteriors or how intervals compare.
- **MCMC on augurs' daily example:** forecasts differ by 13× the range between two cmdstan seeds, so those gaps mean little. cmdstan's chains haven't converged there (see [MCMC diagnostics](#mcmc-diagnostics)).
- **Logistic timings vary.** Changing y by 1e-12 moves the logistic fit on 90 days of 5-minute data between 38 and 55 ms with `augurs.Prophet`, and between 60 and 85 ms with the backend.
- **cmdstan fails on the 1-day series with MCMC.** prophet 1.6.0's `CmdStanPyBackend.sampling` flattens a single-column `beta` to 1-D, and its `len(s) < 2` check looks at the shape from before, so `predict` fails when the model has one feature column. Both augurs variants handle it.
- **The backend doesn't speed up predictions.** With augurs as prophet's backend, predictions run at cmdstan's speed, because prediction stays in prophet's Python.
- **What the times include:** cmdstan's process start and file I/O on each fit, but not compiling the model. Both sides run 4 MCMC chains in parallel.

## MCMC diagnostics

Each fit runs 4 chains of 150 warmup iterations and 150 draws, as `mcmc_samples=300` does, with seed 1. Divergent draws and draws at the maximum tree depth of 10 are as each sampler reports them. Min ESS is the lowest bulk ESS, and max R-hat the highest rank-normalized split R-hat, over `k`, `m`, `sigma_obs` and each `delta` and `beta`, from arviz. Each cell is cmdstan / prophet with the augurs backend / `augurs.Prophet`.

| series | n | fit s | divergent draws | draws at the maximum tree depth | min ESS | min ESS/s | max R-hat | chains moved: backend / augurs |
|---|---:|---|---|---|---|---|---|---|
| peyton-manning (daily) | 2,905 | 42.46 / 0.06 / 0.05 | 0 / 0 / 0 | 532 / 0 / 0 | 136 / 107 / 269 | 3 / 1,783 / 5,536 | 1.04 / 1.03 / 1.03 | 0 / 0 |
| wp-log-R (daily) | 2,863 | 42.29 / 0.05 / 0.05 | 0 / 0 / 0 | 592 / 0 / 0 | 23 / 133 / 222 | 1 / 2,514 / 4,826 | 1.13 / 1.03 / 1.03 | 0 / 0 |
| retail-sales (monthly) | 293 | 3.45 / 0.04 / 0.03 | 0 / 0 / 0 | 116 / 0 / 0 | 135 / 264 / 143 | 39 / 6,716 / 4,414 | 1.03 / 1.03 / 1.04 | 0 / 0 |
| air-passengers (monthly) | 144 | 0.59 / 0.04 / 0.03 | 0 / 0 / 0 | 0 / 0 / 0 | 167 / 303 / 337 | 285 / 8,145 / 11,153 | 1.04 / 1.04 / 1.04 | 0 / 0 |
| augurs daily example | 510 | 7.78 / 0.07 / 0.09 | 0 / 0 / 0 | 568 / 0 / 0 | 5 / 45 / 60 | 1 / 608 / 694 | 2.65 / 1.09 / 1.06 | 0 / 0 |
| synthetic 1-min, 1 day | 1,440 | – / 0.02 / 0.01 | – / 0 / 0 | – / 0 / 0 | – / 125 / 125 | – / 6,514 / 8,576 | – / 1.03 / 1.03 | 0 / 0 |
| synthetic 5-min, 7 days | 2,016 | 22.83 / 0.02 / 0.02 | 0 / 0 / 0 | 586 / 0 / 0 | 124 / 312 / 317 | 5 / 12,827 / 17,370 | 1.04 / 1.04 / 1.06 | 0 / 0 |
| M4 H111 (hourly) | 700 | 4.57 / 0.06 / 0.04 | 0 / 0 / 0 | 0 / 0 / 0 | 284 / 227 / 174 | 62 / 3,953 / 4,785 | 1.04 / 1.03 / 1.03 | 0 / 0 |
| M4 H127 (hourly) | 700 | 2.38 / 0.04 / 0.03 | 0 / 0 / 0 | 0 / 0 / 0 | 379 / 213 / 291 | 159 / 5,240 / 9,103 | 1.06 / 1.04 / 1.06 | 0 / 0 |
| M4 H17 (hourly) | 700 | 7.26 / 0.04 / 0.03 | 0 / 0 / 0 | 170 / 0 / 0 | 293 / 294 / 198 | 40 / 7,480 / 6,063 | 1.03 / 1.03 / 1.04 | 0 / 0 |
| M4 H210 (hourly) | 960 | 12.60 / 0.04 / 0.03 | 0 / 0 / 0 | 595 / 0 / 0 | 17 / 336 / 362 | 1 / 9,255 / 10,962 | 1.16 / 1.03 / 1.03 | 0 / 0 |
| M4 H260 (hourly) | 960 | 12.21 / 0.04 / 0.03 | 0 / 0 / 0 | 596 / 0 / 0 | 42 / 432 / 357 | 3 / 12,205 / 13,581 | 1.08 / 1.03 / 1.03 | 0 / 0 |
| M4 H32 (hourly) | 700 | 8.66 / 0.05 / 0.04 | 0 / 0 / 0 | 466 / 0 / 0 | 226 / 199 / 192 | 26 / 4,201 / 4,869 | 1.03 / 1.03 / 1.03 | 0 / 0 |
| M4 H347 (hourly) | 960 | 3.87 / 0.04 / 0.04 | 0 / 0 / 0 | 0 / 0 / 0 | 243 / 186 / 316 | 63 / 4,730 / 8,825 | 1.04 / 1.03 / 1.05 | 0 / 0 |
| M4 H7 (hourly) | 700 | 5.60 / 0.04 / 0.05 | 0 / 0 / 0 | 8 / 0 / 0 | 167 / 174 / 105 | 30 / 4,081 / 2,215 | 1.03 / 1.04 / 1.04 | 0 / 0 |

- **No fit has a divergent draw.**
- **cmdstan hits the maximum tree depth** on half its draws, and on 89–99% of them for 6 of the 14 series. On those 6, augurs' min ESS is 2–21× cmdstan's. On augurs' daily example cmdstan's chains haven't converged, with R-hat 2.65.
- **augurs never hits it.** All these fits use the default model, a linear trend with additive seasonality, which augurs samples in coordinates whitened by the Hessian at the mode (#629). None of them uses its sampler for logistic trends (#632).
- **On the other 8 series**, cmdstan's min ESS is higher than augurs' on 5. Per second, augurs' min ESS is 39–8,969× cmdstan's, with a median of 168×.
- **R-hat** is above 1.05 for 5 cmdstan fits, 1 backend fit and 3 `augurs.Prophet` fits. augurs' highest is 1.06.

## Where cmdstan's fit time goes

From `overhead.py`, with default settings. The round trip is prophet's `optimize` call with `iter=1`: the files, the process and one iteration. Stan's iterations are the rest of that call. All times are medians of 3 runs.

| series | points | `m.fit()` | prophet's Python | round trip | Stan's iterations |
|---|---:|---:|---:|---:|---:|
| augurs daily example | 510 | 48 ms | 7 ms | 16 ms | 25 ms |
| peyton-manning (daily) | 2,905 | 289 ms | 9 ms | 78 ms | 202 ms |
| synthetic 5-min, 30 days | 8,640 | 462 ms | 13 ms | 141 ms | 308 ms |
| yosemite-temps (5-min) | 18,721 | 2,969 ms | 25 ms | 305 ms | 2,639 ms |
| synthetic 5-min, 90 days | 25,920 | 1,316 ms | 28 ms | 418 ms | 871 ms |

Stan's iterations are most of every fit (52–89%). The round trip grows with the data, because the data goes through files.

## Rerun

From this directory, with `M4_HOURLY` set to the path of the M4 competition's [`Hourly-train.csv`](https://github.com/Mcompetitions/M4-methods/blob/master/Dataset/Train/Hourly-train.csv). Prophet's example data is read from GitHub, so the scripts need network access.

```sh
(cd ../../crates/pyaugurs && uvx maturin build --release -o /tmp/prophet-bench/wheel)
uv venv --python 3.13 /tmp/prophet-bench/env
VIRTUAL_ENV=/tmp/prophet-bench/env uv pip install "prophet==1.6.0" "cmdstanpy==2.0.0" "arviz==1.4.0" /tmp/prophet-bench/wheel/*.whl
/tmp/prophet-bench/env/bin/python -I -W ignore bench.py results.jsonl --repeats 3
/tmp/prophet-bench/env/bin/python -I summ.py results.jsonl
/tmp/prophet-bench/env/bin/python -I -W ignore noise.py "M4 H32 (hourly)" default
/tmp/prophet-bench/env/bin/python -I -W ignore noise.py "augurs daily example" "US holidays"
/tmp/prophet-bench/env/bin/python -I -W ignore overhead.py
```

`bench.py` appends to its output file, and `--only REGEX` picks cases by `series | config`.

## All cases

Times are in milliseconds.

| series | n | config | fit ms: stan / backend / augurs | fit speedup: backend / augurs | predict ms: stan / augurs | horizon gap %: noise / backend / augurs |
|---|---:|---|---|---|---|---|
| peyton-manning (daily) | 2,905 | default | 285.4 / 10.1 / 2.6 | 28× / 108× | 214.9 / 10.0 | 0.11 / 0.01 / 0.24 |
| peyton-manning (daily) | 2,905 | multiplicative | 254.6 / 29.7 / 15.2 | 9× / 17× | 216.5 / 10.7 | 0.09 / 0.05 / 0.05 |
| peyton-manning (daily) | 2,905 | logistic | 177.7 / 28.3 / 35.7 | 6× / 5× | 1,726 / 14.4 | 0.24 / 0.51 / 0.31 |
| peyton-manning (daily) | 2,905 | US holidays | 317.4 / 17.1 / 5.4 | 19× / 58× | 233.0 / 13.3 | 0.05 / 0.25 / 0.13 |
| peyton-manning (daily) | 2,905 | mcmc 300 | 42,457 / 60.0 / 48.5 | 708× / 875× | 784.9 / 114.8 | 0.15 / 0.17 / 0.18 |
| wp-log-R (daily) | 2,863 | default | 280.8 / 11.4 / 2.7 | 25× / 104× | 205.6 / 11.3 | 0.11 / 0.07 / 0.07 |
| wp-log-R (daily) | 2,863 | multiplicative | 416.7 / 56.4 / 33.0 | 7× / 13× | 206.5 / 10.7 | 0.07 / 0.08 / 0.19 |
| wp-log-R (daily) | 2,863 | logistic | 197.9 / 26.1 / 22.3 | 8× / 9× | 1,687 / 14.5 | 0.12 / 0.12 / 0.08 |
| wp-log-R (daily) | 2,863 | US holidays | 404.3 / 17.5 / 6.3 | 23× / 65× | 222.0 / 13.3 | 0.11 / 0.10 / 0.06 |
| wp-log-R (daily) | 2,863 | mcmc 300 | 42,288 / 52.8 / 46.1 | 801× / 917× | 763.4 / 122.3 | 0.18 / 0.17 / 0.15 |
| retail-sales (monthly) | 293 | default | 31.7 / 6.0 / 0.9 | 5× / 35× | 28.9 / 1.7 | 0.12 / 0.07 / 0.05 |
| retail-sales (monthly) | 293 | multiplicative | 33.9 / 8.3 / 2.9 | 4× / 12× | 28.5 / 1.7 | 0.05 / 0.04 / 0.10 |
| retail-sales (monthly) | 293 | logistic | 25.0 / 7.8 / 2.0 | 3× / 13× | 55.1 / 2.5 | 0.35 / 0.72 / 0.62 |
| retail-sales (monthly) | 293 | US holidays | 39.8 / 15.4 / 3.1 | 3× / 13× | 51.8 / 4.1 | 0.29 / 0.15 / 0.04 |
| retail-sales (monthly) | 293 | mcmc 300 | 3,448 / 39.3 / 32.3 | 88× / 107× | 234.9 / 7.7 | 0.05 / 0.05 / 0.18 |
| air-passengers (monthly) | 144 | default | 12.9 / 5.4 / 0.4 | 2× / 29× | 19.9 / 1.6 | 0.04 / 0.01 / 0.02 |
| air-passengers (monthly) | 144 | multiplicative | 14.6 / 6.2 / 0.7 | 2× / 20× | 20.9 / 1.5 | 0.40 / 0.31 / 0.66 |
| air-passengers (monthly) | 144 | logistic | 17.5 / 6.2 / 0.7 | 3× / 26× | 30.3 / 1.8 | 0.01 / 0.01 / 0.01 |
| air-passengers (monthly) | 144 | US holidays | 23.6 / 11.6 / 2.1 | 2× / 11× | 35.6 / 3.1 | 0.07 / 0.06 / 0.06 |
| air-passengers (monthly) | 144 | mcmc 300 | 586.3 / 37.2 / 30.2 | 16× / 19× | 206.1 / 5.1 | 0.27 / 0.26 / 0.27 |
| yosemite-temps (5-min) | 18,721 | default | 2,932 / 18.3 / 9.1 | 160× / 323× | 1,343 / 52.8 | 0.09 / 0.16 / 0.21 |
| yosemite-temps (5-min) | 18,721 | logistic | 3,940 / 429.1 / 140.7 | 9× / 28× | 62,387 / 73.5 | 0.19 / 0.67 / 0.53 |
| yosemite-temps (5-min) | 18,721 | US holidays | 5,363 / 32.5 / 14.7 | 165× / 366× | 1,368 / 55.4 | 0.12 / 0.09 / 0.10 |
| augurs daily example | 510 | default | 47.6 / 8.0 / 1.8 | 6× / 26× | 47.0 / 2.1 | 9.04 / 9.42 / 9.89 |
| augurs daily example | 510 | multiplicative | 431.4 / 66.2 / 63.1 | 7× / 7× | 42.9 / 3.0 | 95.80 / 5.17 / 8.61 |
| augurs daily example | 510 | logistic | 42.4 / 10.1 / 3.6 | 4× / 12× | 130.5 / 2.9 | 4.40 / 4.67 / 4.57 |
| augurs daily example | 510 | US holidays | 72.3 / 10.7 / 3.2 | 7× / 22× | 52.6 / 3.0 | 0.55 / 0.70 / 2.56 |
| augurs daily example | 510 | mcmc 300 | 7,778 / 73.8 / 87.2 | 105× / 89× | 301.5 / 25.7 | 1294.84 / 574.02 / 719.09 |
| synthetic 1-min, 1 day | 1,440 | default | 83.8 / 5.8 / 0.9 | 15× / 98× | 106.4 / 6.4 | 0.14 / 0.16 / 0.16 |
| synthetic 1-min, 1 day | 1,440 | multiplicative | 84.7 / 5.2 / 0.9 | 16× / 97× | 106.9 / 6.4 | 0.14 / 0.16 / 0.16 |
| synthetic 1-min, 1 day | 1,440 | logistic | 52.4 / 15.6 / 10.0 | 3× / 5× | 402.8 / 9.2 | 1.15 / 0.74 / 0.74 |
| synthetic 1-min, 1 day | 1,440 | mcmc 300 | nan / 19.2 / 14.6 | nan× / nan× | nan / 29.7 | nan / nan / nan |
| synthetic 5-min, 7 days | 2,016 | default | 99.5 / 6.1 / 1.0 | 16× / 98× | 146.3 / 8.4 | 0.09 / 0.23 / 0.10 |
| synthetic 5-min, 7 days | 2,016 | multiplicative | 108.2 / 10.6 / 6.0 | 10× / 18× | 146.8 / 9.5 | 0.03 / 0.12 / 0.12 |
| synthetic 5-min, 7 days | 2,016 | logistic | 140.0 / 15.3 / 6.7 | 9× / 21× | 711.8 / 11.8 | 0.33 / 0.14 / 0.06 |
| synthetic 5-min, 7 days | 2,016 | mcmc 300 | 22,834 / 24.4 / 18.3 | 937× / 1251× | 559.1 / 43.5 | 0.21 / 0.22 / 0.15 |
| synthetic 5-min, 30 days | 8,640 | default | 457.5 / 10.6 / 3.6 | 43× / 127× | 623.8 / 27.1 | 0.03 / 0.02 / 0.04 |
| synthetic 5-min, 30 days | 8,640 | multiplicative | 386.3 / 13.0 / 6.1 | 30× / 63× | 614.4 / 26.1 | 0.02 / 0.00 / 0.00 |
| synthetic 5-min, 30 days | 8,640 | logistic | 443.4 / 45.0 / 38.0 | 10× / 12× | 14,732 / 36.2 | 0.03 / 0.00 / 0.02 |
| synthetic 5-min, 90 days | 25,920 | default | 1,321 / 22.4 / 9.4 | 59× / 140× | 1,869 / 74.6 | 0.02 / 0.00 / 0.03 |
| synthetic 5-min, 90 days | 25,920 | multiplicative | 989.3 / 19.1 / 8.2 | 52× / 121× | 1,887 / 84.3 | 0.01 / 0.02 / 0.03 |
| synthetic 5-min, 90 days | 25,920 | logistic | 1,696 / 54.1 / 48.2 | 31× / 35× | 119,014 / 111.6 | 0.00 / 0.15 / 0.07 |
| synthetic 5-min, 90 days | 25,920 | US holidays | 1,438 / 38.1 / 15.6 | 38× / 92× | 2,053 / 90.9 | 0.01 / 0.01 / 0.01 |
| synthetic hourly, 1 year | 8,760 | default | 506.0 / 11.5 / 3.7 | 44× / 137× | 630.3 / 26.3 | 0.09 / 0.01 / 0.05 |
| synthetic hourly, 1 year | 8,760 | multiplicative | 498.8 / 15.7 / 5.6 | 32× / 89× | 634.8 / 26.4 | 0.05 / 0.07 / 0.15 |
| synthetic hourly, 1 year | 8,760 | logistic | 780.1 / 78.3 / 54.3 | 10× / 14× | 16,102 / 38.0 | 0.05 / 0.09 / 0.02 |
| synthetic hourly, 1 year | 8,760 | US holidays | 823.5 / 19.9 / 6.7 | 41× / 122× | 650.5 / 30.0 | 0.01 / 0.05 / 0.06 |
| synthetic daily, 10 years | 3,653 | default | 242.8 / 10.1 / 2.6 | 24× / 95× | 274.6 / 11.9 | 0.00 / 0.00 / 0.00 |
| synthetic daily, 10 years | 3,653 | multiplicative | 470.8 / 48.0 / 39.9 | 10× / 12× | 274.2 / 13.9 | 0.04 / 0.04 / 0.04 |
| synthetic daily, 10 years | 3,653 | logistic | 620.9 / 81.7 / 88.9 | 8× / 7× | 2,776 / 17.6 | 0.01 / 0.00 / 0.01 |
| synthetic daily, 10 years | 3,653 | US holidays | 271.2 / 17.7 / 5.6 | 15× / 48× | 294.0 / 15.9 | 0.02 / 0.02 / 0.01 |
| M4 H111 (hourly) | 700 | default | 33.5 / 6.7 / 0.7 | 5× / 50× | 58.3 / 3.0 | 0.83 / 0.62 / 0.86 |
| M4 H111 (hourly) | 700 | multiplicative | 34.4 / 8.0 / 1.3 | 4× / 27× | 55.8 / 2.9 | 0.80 / 0.49 / 0.63 |
| M4 H111 (hourly) | 700 | logistic | 58.7 / 9.7 / 4.6 | 6× / 13× | 144.9 / 3.9 | 0.03 / 0.07 / 0.23 |
| M4 H111 (hourly) | 700 | mcmc 300 | 4,573 / 57.3 / 36.4 | 80× / 125× | 385.8 / 18.6 | 0.28 / 0.21 / 0.22 |
| M4 H127 (hourly) | 700 | default | 31.0 / 6.2 / 0.5 | 5× / 67× | 57.1 / 2.8 | 0.05 / 0.04 / 0.02 |
| M4 H127 (hourly) | 700 | multiplicative | 33.7 / 7.9 / 1.8 | 4× / 19× | 54.6 / 3.3 | 0.23 / 0.12 / 0.03 |
| M4 H127 (hourly) | 700 | logistic | 29.8 / 8.0 / 1.6 | 4× / 18× | 146.1 / 3.8 | 0.00 / 0.00 / 0.00 |
| M4 H127 (hourly) | 700 | mcmc 300 | 2,384 / 40.6 / 32.0 | 59× / 74× | 330.5 / 19.0 | 0.21 / 0.18 / 0.19 |
| M4 H17 (hourly) | 700 | default | 37.3 / 6.8 / 0.9 | 6× / 42× | 54.9 / 2.8 | 0.08 / 0.04 / 0.10 |
| M4 H17 (hourly) | 700 | multiplicative | 55.5 / 11.0 / 3.8 | 5× / 15× | 55.0 / 2.8 | 0.10 / 0.03 / 0.17 |
| M4 H17 (hourly) | 700 | logistic | 48.1 / 13.0 / 4.0 | 4× / 12× | 145.7 / 3.9 | 0.11 / 0.07 / 0.17 |
| M4 H17 (hourly) | 700 | mcmc 300 | 7,256 / 39.3 / 32.7 | 185× / 222× | 334.0 / 19.0 | 0.20 / 0.08 / 0.17 |
| M4 H210 (hourly) | 960 | default | 109.9 / 7.3 / 1.5 | 15× / 73× | 73.1 / 3.4 | 0.02 / 0.05 / 0.03 |
| M4 H210 (hourly) | 960 | multiplicative | 61.1 / 10.4 / 4.3 | 6× / 14× | 71.4 / 3.5 | 0.13 / 0.04 / 0.03 |
| M4 H210 (hourly) | 960 | logistic | 138.4 / 21.1 / 12.8 | 7× / 11× | 227.6 / 5.1 | 0.04 / 0.03 / 0.05 |
| M4 H210 (hourly) | 960 | mcmc 300 | 12,602 / 36.3 / 33.0 | 347× / 382× | 392.1 / 24.5 | 0.06 / 0.03 / 0.03 |
| M4 H260 (hourly) | 960 | default | 83.2 / 6.8 / 1.8 | 12× / 46× | 70.7 / 3.4 | 0.02 / 0.05 / 0.02 |
| M4 H260 (hourly) | 960 | multiplicative | 66.8 / 12.0 / 3.0 | 6× / 22× | 71.2 / 3.5 | 0.07 / 0.03 / 0.02 |
| M4 H260 (hourly) | 960 | logistic | 135.1 / 18.9 / 23.0 | 7× / 6× | 227.4 / 5.9 | 0.03 / 0.04 / 0.05 |
| M4 H260 (hourly) | 960 | mcmc 300 | 12,208 / 35.4 / 26.3 | 345× / 464× | 389.2 / 22.9 | 0.05 / 0.03 / 0.03 |
| M4 H32 (hourly) | 700 | default | 41.9 / 6.9 / 1.4 | 6× / 31× | 54.6 / 2.8 | 0.11 / 0.75 / 0.82 |
| M4 H32 (hourly) | 700 | multiplicative | 73.6 / 12.6 / 5.5 | 6× / 13× | 56.4 / 2.8 | 0.06 / 0.36 / 0.29 |
| M4 H32 (hourly) | 700 | logistic | 39.7 / 9.9 / 3.6 | 4× / 11× | 142.0 / 3.8 | 0.52 / 0.34 / 0.34 |
| M4 H32 (hourly) | 700 | mcmc 300 | 8,659 / 47.4 / 39.4 | 183× / 220× | 329.4 / 18.1 | 0.24 / 0.12 / 0.19 |
| M4 H347 (hourly) | 960 | default | 42.1 / 6.4 / 0.6 | 7× / 76× | 71.9 / 3.5 | 0.02 / 0.04 / 0.03 |
| M4 H347 (hourly) | 960 | multiplicative | 53.3 / 8.0 / 3.0 | 7× / 18× | 72.1 / 3.5 | 0.20 / 0.19 / 0.13 |
| M4 H347 (hourly) | 960 | logistic | 34.1 / 7.6 / 1.4 | 4× / 24× | 226.0 / 4.8 | 0.00 / 0.00 / 0.00 |
| M4 H347 (hourly) | 960 | mcmc 300 | 3,865 / 39.4 / 35.8 | 98× / 108× | 391.3 / 23.1 | 0.31 / 0.29 / 0.24 |
| M4 H7 (hourly) | 700 | default | 42.8 / 6.3 / 0.7 | 7× / 59× | 56.3 / 2.8 | 0.63 / 0.29 / 0.16 |
| M4 H7 (hourly) | 700 | multiplicative | 51.9 / 11.5 / 3.8 | 4× / 14× | 54.1 / 3.2 | 1.71 / 1.32 / 1.05 |
| M4 H7 (hourly) | 700 | logistic | 46.2 / 10.4 / 5.9 | 4× / 8× | 143.5 / 3.9 | 0.42 / 0.51 / 0.31 |
| M4 H7 (hourly) | 700 | mcmc 300 | 5,601 / 42.7 / 47.3 | 131× / 118× | 325.7 / 18.3 | 0.17 / 0.11 / 0.13 |

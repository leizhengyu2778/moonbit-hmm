# References, Upstream Attribution & Provenance (`SOURCES.md`)

All source code, CLI tooling, test suites, SVG renderers, and verification scripts in `leizhengyu2778/hmm` (`moonbit-hmm`) are original, clean-room MoonBit (`moonc >= 1.0.0-rc1`) implementations licensed under the **Apache License, Version 2.0** (`LICENSE`), accompanied by [`NOTICE`](NOTICE), with **zero third-party runtime dependencies** (depends solely on `moonbitlang/core`, zero C FFI).

## License Integrity

- Root [`LICENSE`](LICENSE) is the **verbatim, unmodified official OSI Apache License 2.0 text** (`https://www.apache.org/licenses/LICENSE-2.0.txt`, 11,358 bytes, 202 lines, SHA-256 `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30`), verified continuously on every CI run by `tools/verify-package.py` and `verification/verify_oracle.py`.
- Upstream `hmmlearn/hmmlearn` attribution and its complete verbatim BSD-3-Clause license notice are preserved in [`NOTICE`](NOTICE) per Apache-2.0 Section 4(d) and BSD-3-Clause conditions.

## Upstream Port Target

- **`hmmlearn/hmmlearn`** (`https://github.com/hmmlearn/hmmlearn`, version `0.3.3`, **BSD-3-Clause License**, Copyright (c) 2014 hmmlearn authors and contributors):
  - API & mathematical semantics faithfully ported in pure MoonBit 1.0:
    - Log-space Forward-Backward (`forward_log`, `backward_log`), causal online filtering (`compute_filtered_log`, `filter_proba`, `predict_next_state_proba`), posterior state occupancy $\gamma_t(i)$, pairwise expected transition counts $\xi_t(i, j)$, Viterbi maximum-joint-probability decoding, MAP posterior decoding, multi-restart EM (`fit_best`), and multi-sequence batching via `lengths`.
    - `CategoricalHMM`: discrete symbol emissions, Dirichlet prior / `min_prob` smoothing, selective parameter freezing (`params`), `score`, `score_samples`, `decode`, `predict`, `predict_proba`, `fit`, `sample`, `aic`, `bic`, stationary distribution.
    - `GaussianHMM`: multivariate Gaussian emissions with all 4 covariance parameterizations (`Spherical`, `Diag`, `Full`, `Tied`), Cholesky log-determinant & triangular solves, `min_covar` regularization, K-means++ deterministic initialization, conjugate priors (`means_prior`/`means_weight`/`covars_prior`/`covars_weight`), and full EM updates.
    - `PoissonHMM`: multivariate non-negative integer count emissions with exact $\ln(k!)$ (table + Lanczos `lgamma`), Gamma prior / MLE EM updates, and exact Poisson sampling.
    - `GMMHMM`: Gaussian Mixture emissions with $M$ mixture components per hidden state, all 4 covariance types (`Spherical`, `Diag`, `Full`, `Tied`), log-space mixture responsibilities $\gamma_t(i, m)$, 2-level K-means++ initialization, and full EM updates.
  - **Intentional Mathematical Clarifications**:
    - `GMMHMM::n_free_params()` counts `n_components * (n_mix - 1)` free mixture-weight degrees of freedom (since each of the `n_components` hidden states has its own normalized mixture-weight simplex of size `n_mix`), whereas upstream `hmmlearn 0.3.3` `_emissions.py` line 183 computes `n_mix - 1`. `CategoricalHMM`, `GaussianHMM`, and `PoissonHMM` free-parameter counts match `hmmlearn 0.3.3` identically.
    - `moonbit-hmm` adds causal online forward filtering (`filter_proba`, `predict_next_state_proba`), deterministic multi-restart `fit_best`, automated AIC/BIC hidden-state model selection (`select_best_categorical`/`select_best_gaussian`/`select_best_poisson`/`select_best_gmm`), an independent probability-conservation and EM-monotonicity audit certificate (`HmmAuditCertificate`), fail-closed unknown-key/dimension JSON round-trip validation (`HmmWorkload::validate`), and zero-dependency offline SVG rendering.

## Classical Algorithmic & Mathematical Literature

1. **Hidden Markov Models & Baum-Welch EM**
   - L. R. Rabiner (1989), *"A Tutorial on Hidden Markov Models and Selected Applications in Speech Recognition"*, *Proceedings of the IEEE*, 77(2), 257–286, DOI `10.1109/5.18626`.
   - L. E. Baum, T. Petrie, G. Soules, & N. Weiss (1970), *"A Maximization Technique Occurring in the Statistical Analysis of Probabilistic Functions of Markov Chains"*, *Annals of Mathematical Statistics*, 41(1), 164–171.
   - A. J. Viterbi (1967), *"Error Bounds for Convolutional Codes and an Asymptotically Optimum Decoding Algorithm"*, *IEEE Transactions on Information Theory*, 13(2), 260–269.
   - X. Huang, A. Acero, & H.-W. Hon (2001), *Spoken Language Processing*, Prentice Hall, pp. 443–445 (Gaussian & GMM HMM MAP/EM covariance updates referenced by `hmmlearn`).
   - W. Zucchini, I. L. MacDonald, & R. Langrock (2016), *Hidden Markov Models for Time Series: An Introduction Using R* (2nd ed.), CRC Press, Chapter 1 (USGS 1900–2006 major earthquake count Poisson-HMM model selection benchmark).
   - W. Härdle (1991), *Smoothing Techniques: With Implementation in S*, Springer (tabulated 272-observation bivariate Old Faithful geyser eruption-duration and waiting-time series; distinct from the 299-observation August 1–15, 1985 series analyzed in A. Azzalini & A. W. Bowman (1990), *"A Look at Some Data on the Old Faithful Geyser"*, *Journal of the Royal Statistical Society: Series C (Applied Statistics)*, 39(3), 357–365).

2. **Numerical Linear Algebra, Special Functions & Deterministic Sampling**
   - C. Lanczos (1964), *"A Precision Approximation of the Gamma Function"*, *SIAM Journal on Numerical Analysis*, Series B, 1(1), 86–96 (Godfrey $g=7$, 9-term coefficients for $\ln\Gamma(z)$).
   - G. E. P. Box & M. E. Muller (1958), *"A Note on the Generation of Random Normal Deviates"*, *Annals of Mathematical Statistics*, 29(2), 610–611.
   - D. Arthur & S. Vassilvitskii (2007), *"k-means++: The Advantages of Careful Seeding"*, *SODA 2007*, pp. 1027–1035.
   - W. Hörmann (1993), *"The Transformed Rejection Method for Generating Poisson Random Variables"*, *Insurance: Mathematics and Economics*, 12(1), 39–45 (exact fast sampling for $\lambda \ge 30$).
   - G. L. Steele, D. Lea, & C. H. Flood (2014), *"Fast Splittable Pseudorandom Number Generators"* (SplitMix64), *OOPSLA 2014*.

## Built-in Benchmarks & Example Data Provenance (Three-Tier Classification)

Every built-in benchmark (`benchmarks.mbt`) and JSON example workload (`examples/*.json`) is explicitly classified by legal provenance:

| Tier | Benchmark | File / Generator | Model Family | License / Legal Basis & Description |
| --- | --- | --- | --- | --- |
| **Category A: Original Synthetic** | `casino` | `examples/casino_categorical.json` / `benchmark_casino` | `CategoricalHMM` | **Apache-2.0 (Original)**. Classic 2-state Fair vs Loaded 6-sided die motif with freshly synthesized parameters & sequence |
| **Category A: Original Synthetic** | `weather` | `examples/weather_categorical.json` / `benchmark_weather` | `CategoricalHMM` | **Apache-2.0 (Original)**. 3-state Sunny/Cloudy/Rainy -> Walk/Shop/Clean discrete chain |
| **Category A: Original Synthetic** | `market_regimes` | `examples/regime_gaussian_full.json` / `benchmark_market_regimes` | `GaussianHMM` (`Full`) | **Apache-2.0 (Original)**. 3-regime 2D correlated return-and-volatility switching series |
| **Category A: Original Synthetic** | `sensor_diag` | `examples/regime_gaussian_diag.json` | `GaussianHMM` (`Diag`) | **Apache-2.0 (Original)**. 2-state 3D diagonal-covariance industrial telemetry sequence |
| **Category A: Original Synthetic** | `server_counts` | `examples/counts_poisson.json` / `benchmark_sensor_counts` | `PoissonHMM` | **Apache-2.0 (Original)**. 3-state 2D request/error Poisson count burst sequence |
| **Category A: Original Synthetic** | `bimodal_gmm` | `examples/bimodal_gmm.json` / `benchmark_bimodal_gmm` | `GMMHMM` (`Full`) | **Apache-2.0 (Original)**. 2-state, 2-mixture 2D bimodal telemetry switching model |
| **Category B: Public Domain** | `usgs_earthquakes` | `examples/usgs_earthquakes_poisson.json` / `benchmark_usgs_earthquakes` | `PoissonHMM` | **Public Domain (17 U.S.C. § 105 — U.S. Federal Government Work)**. U.S. Geological Survey (`earthquake.usgs.gov`) annual worldwide magnitude $\ge 7.0$ earthquake counts (1900–2006, $T = 107$ years); uncopyrightable historical geophysical measurements & canonical benchmark in Zucchini/MacDonald/Langrock Ch. 1 and `hmmlearn`'s `PoissonHMM` tutorial |
| **Category B: Factual Physical Data** | `old_faithful` | `examples/old_faithful_gaussian_full.json` / `benchmark_old_faithful` | `GaussianHMM` (`Full`) | **Uncopyrightable Empirical Physical Measurements** (cf. *Feist Publications, Inc. v. Rural Telephone Service Co.*, 499 U.S. 340 (1991)). 272 consecutive bivariate `(eruption_duration, waiting_time)` physical measurements of Yellowstone National Park's Old Faithful Geyser as tabulated in W. Härdle (1991) (distinct from Azzalini & Bowman 1990's 299-observation series); freshly encoded raw numeric pairs only, with no R/GPL source code, documentation, or third-party archive files copied |
| **Category C: Original Verification Harness (Offline External Oracles)** | `verify_oracle.py` | `verification/verify_oracle.py` | All 4 models (12 configs) | **Original Apache-2.0 Test Script; External Python Oracles Offline Only (Not Bundled/Linked)**. The harness script itself is original Apache-2.0 code included in the repository and Mooncakes archive for reproducibility; third-party Python dependencies (`NumPy`, `SciPy`, `hmmlearn`, BSD-3-Clause) are imported only during offline/CI verification and are never bundled or linked |

## Independent Verification Harness & Offline External Dependencies (Not Bundled or Linked)

- [`verification/verify_oracle.py`](verification/verify_oracle.py) (original Apache-2.0 test harness included in the repository and archive for reproducibility) invokes external Python 3 + **NumPy** & **SciPy** (`BSD-3-Clause`, offline verification dependencies never bundled into or linked with the MoonBit library) to run an independent clean-room reference HMM implementation head-to-head against `moonbit-hmm` across JS, Wasm-GC, and Native backends. When upstream `hmmlearn` (`BSD-3-Clause`) is installed (as configured in `.github/workflows/ci.yml`), the script automatically executes an additional head-to-head differential test suite directly against upstream `hmmlearn.hmm`.

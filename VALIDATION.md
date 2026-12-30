# Validation & Verification Report (`VALIDATION.md`)

This document records the reproducible verification matrix, numerical accuracy evidence, release performance benchmarks, package integrity gates, and explicit compatibility boundaries for **`leizhengyu2778/hmm` (`moonbit-hmm`) `v0.2.3`**.

---

## 1. Verified Toolchain & Environment

- **MoonBit Compiler**: `moonc >= 1.0.0-rc3` (enforced by [`tools/check-moonc-version.py`](tools/check-moonc-version.py); verified locally on `moonc v1.0.0-rc3+59b6157b9` / `moon 0.1.20261218` and in GitHub Actions `ubuntu-24.04` CI).
- **Compilation Backends**: JavaScript (`js`), WebAssembly GC (`wasm-gc`), and Native (`native`) — all checked, tested, and release-built with `--deny-warn` and zero warnings.
- **Runtime Dependencies**: Zero third-party dependencies (`moonbitlang/core` only), zero C FFI.
- **External Offline Verification Oracles (CI & Local Dev Only — Never Linked or Bundled)**:
  - **Independent Clean-Room Python + NumPy + SciPy HMM Oracle**: [`verification/verify_oracle.py`](verification/verify_oracle.py) (`numpy 2.5.1`, `scipy 1.18.1`, BSD-3-Clause).
  - **Upstream `hmmlearn` Head-to-Head Differential Suite**: Automatically executed by [`verification/verify_oracle.py`](verification/verify_oracle.py) whenever `hmmlearn` is installed, and run unconditionally in [`.github/workflows/ci.yml`](.github/workflows/ci.yml) (`pip install numpy scipy hmmlearn`).

---

## 2. Independent Python + NumPy + SciPy Oracle & 3-Backend Parity (12 Configurations)

[`verification/verify_oracle.py`](verification/verify_oracle.py) executes the compiled release binaries of [`cmd/audit_suite`](cmd/audit_suite/main.mbt) across `js` (Node.js), `wasm-gc` (`moonrun`), and `native` (native executable), checks byte-for-byte OSI Apache-2.0 `LICENSE` SHA-256 (`cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30`), verifies 3-backend drift, and compares initial log-likelihoods, smoothed posteriors $\gamma_t(i)$, causal online filtered probabilities $P(z_t \mid x_{0:t})$, Viterbi paths and scores, MAP scores, stationary distributions, AIC/BIC, and Baum-Welch EM traces & fitted parameters across **all 12 configurations** (all 4 `GaussianHMM` covariances, all 4 `GMMHMM` covariances, `CategoricalHMM`, `PoissonHMM`, plus two real-world empirical physical datasets: 107-year USGS Major Earthquakes 1900–2006 and 272-event Yellowstone Old Faithful Geyser) against an independent clean-room NumPy/SciPy implementation:

```bash
python3 verification/verify_oracle.py
```

| Model Configuration | Multi-Seq (`lengths`) | Max `|dLL|` vs SciPy | Max `|dPost/dFilt|` vs SciPy | Max `|dEM_LL|` vs SciPy | Max `|dParam|` vs SciPy | Max 3-Backend Drift (`js`/`wasm-gc`/`native`) | Audit Certified |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `CategoricalHMM` (2×3, Viterbi + MAP + Stationary) | `[14, 10]` | `0.000e+00` | `8.882e-16` | `7.105e-15` | `6.661e-16` | `3.553e-15` | Yes |
| `GaussianHMM` (`Full`, 2×2D) | `[10, 6]` | `3.553e-15` | `2.220e-16` | `7.550e-15` | `1.388e-17` | `0.000e+00` | Yes |
| `GaussianHMM` (`Diag`, 2×2D) | `[10, 6]` | `0.000e+00` | `8.882e-16` | `3.553e-15` | `5.551e-17` | `0.000e+00` | Yes |
| `GaussianHMM` (`Spherical`, 2×2D) | `[10, 6]` | `0.000e+00` | `1.776e-15` | `3.553e-15` | `1.665e-16` | `0.000e+00` | Yes |
| `GaussianHMM` (`Tied`, 2×2D) | `[10, 6]` | `3.553e-15` | `1.776e-15` | `5.329e-15` | `1.110e-16` | `8.882e-16` | Yes |
| `PoissonHMM` (2×2D, incl. `k > 20` Lanczos `lgamma`) | `[12]` | `6.395e-14` | `2.449e-27` | `6.395e-14` | `5.551e-16` | `0.000e+00` | Yes |
| `GMMHMM` (`Full`, 2 states × 2 mix × 2D) | `[10, 6]` | `0.000e+00` | `4.441e-16` | `1.510e-14` | `1.998e-15` | `1.110e-15` | Yes |
| `GMMHMM` (`Diag`, 2 states × 2 mix × 2D) | `[10, 6]` | `7.105e-15` | `1.776e-15` | `1.066e-14` | `4.441e-16` | `0.000e+00` | Yes |
| `GMMHMM` (`Spherical`, 2 states × 2 mix × 2D) | `[10, 6]` | `7.105e-15` | `2.220e-16` | `7.105e-15` | `5.551e-16` | `1.776e-15` | Yes |
| `GMMHMM` (`Tied`, 2 states × 2 mix × 2D) | `[10, 6]` | `0.000e+00` | `1.776e-15` | `3.553e-15` | `3.886e-16` | `3.997e-15` | Yes |
| `USGS Earthquakes` (`PoissonHMM`, 3-state, 1900–2006, 10-step EM) | `[107]` | `1.705e-13` | `5.229e-14` | `1.535e-12` | `2.487e-14` | `1.137e-12` | Yes |
| `Old Faithful Geyser` (`GaussianHMM Full`, 2-state, 2D, 10-step EM) | `[272]` | `0.000e+00` | `1.464e-13` | `4.547e-12` | `2.132e-14` | `0.000e+00` | Yes |

- **Global Maximum Numerical Error vs Independent NumPy/SciPy Oracle**: **`4.547e-12`** across all 12 configurations (**`6.395e-14`** across the 10 core synthetic configs; Viterbi & MAP state paths 100% exact; causal `filter_proba[-1] == posteriors[-1]` exact to `< 1e-12`).
- **Global Maximum 3-Backend Drift (`js` vs `wasm-gc` vs `native`)**: **`1.137e-12`** across all 12 configurations (**`0.000e+00`** on `old_faithful` and **`<= 3.997e-15`** across the 10 synthetic configs).
- **Audit Certificates**: All 12 model configurations pass `HmmAuditCertificate` (`certified = true`, `forward_backward_logprob_error < 1e-12`, `max_posterior_sum_error < 1e-13`, `max_xi_marginal_error < 1e-12`, `covariance_spd_ok = true`, `em_monotone = true`).
- **Live Upstream `hmmlearn 0.3.3` Head-to-Head CI Evidence (GitHub Actions Run [`52561355998`](https://github.com/leizhengyu2778/moonbit-hmm/actions/runs/52561355998))**:
  - Verified directly against PyPI `hmmlearn 0.3.3` across all **12** configurations on `ubuntu-24.04` + `moonc v1.0.0-rc3+59b6157b9` (`max dLL = 1.705e-13`, `max dEM_LL = 2.274e-12`):
    - `CategoricalHMM`: `dLL = 0.000e+00`, `dPost = 1.804e-16`, `dEM5_LL = 0.000e+00`, `dAIC = 0.000e+00`
    - `GaussianHMM` (`Full` / `Diag` / `Spherical` / `Tied`): `dLL = 0.000e+00`, `dEM5_LL <= 4.441e-15`, `dAIC = 0.000e+00`
    - `PoissonHMM`: `dLL = 6.395e-14`, `dPost = 2.449e-27`, `dEM5_LL = 2.132e-14`, `dAIC = 1.279e-13`
    - `GMMHMM` (`Full` / `Diag` / `Spherical` / `Tied`): `dLL <= 7.105e-15`, `dPost <= 1.776e-15`, `dVitLL = 0.000e+00`
    - `USGS Earthquakes` (1900–2006, 3-state `PoissonHMM`, 10-step EM): `dLL = 1.705e-13`, `dPost = 5.229e-14`, `dEM10_LL = 3.411e-13`, `dAIC = 3.411e-13`
    - `Old Faithful Geyser` (2-state `GaussianHMM Full`, 2D, $T=272$, 10-step EM): `dLL = 0.000e+00`, `dPost = 1.464e-13`, `dEM10_LL = 2.274e-12`, `dAIC = 0.000e+00`
  - **Live Mooncakes Publication**: [`leizhengyu2778/hmm@0.2.3`](https://mooncakes.io/docs/leizhengyu2778/hmm) (`HTTP 200`, `build_status: success`).

---

## 3. Test Suite Coverage (52 Tests Across All 3 Backends)

All **52 tests** pass identically in both debug and `--release` modes on `js`, `wasm-gc`, and `native` under `--deny-warn`, with zero `.unwrap()`, zero `panic()`, zero `abort()`, and zero `_ => ()` wildcard ignore paths across all 20 non-test `.mbt` files (core library, `js/`, `cmd/*`, and `examples/public_consumer/`):

| Test File | Count | Scope |
| --- | :---: | --- |
| `math_core_wbtest.mbt` | 7 | White-box invariants: extreme-shift `logsumexp`/`log_normalize` without overflow/underflow, `lgamma`/`log_factorial` continuity & exact `100!`, Cholesky `L L^T = A` & `A A^-1 = I` + non-SPD rejection, adversarial `ensure_spd_matrix` jitter + diagonal fallback recovery, stationary left-eigenvector & periodic chain fallback, brute-force $2^4$ Forward-Backward/Xi/Viterbi exact enumeration, SplitMix64 determinism & Knuth/Hörmann PTRS Poisson moments |
| `categorical_poisson_test.mbt` | 4 | Dishonest Casino inference/Viterbi/MAP/AIC/BIC/audit, multi-sequence Baum-Welch EM recovery, selective parameter freezing (`params="st"`), Dirichlet smoothing (`emissionprob_prior`), PoissonHMM multivariate recovery, zero-rate edge case, invalid symbol/negative count diagnostics |
| `gaussian_gmm_test.mbt` | 5 | `GaussianHMM` all 4 covariance types (`Spherical`, `Diag`, `Full`, `Tied`) EM + SPD audit, cross-covariance equivalence (`Spherical == Diag == Full`, `Tied == Full`), selective freezing, non-SPD rejection, `GMMHMM` all 4 covariance types EM + audit, `GMMHMM(n_mix=1) == GaussianHMM` exact 1-step EM equivalence |
| `json_svg_benchmarks_test.mbt` | 3 | Lossless JSON round-trip across all 4 models & built-in benchmarks, strict JSON validation (syntax, duplicate keys, schema mismatch, bad simplex, non-SPD matrix, non-integer Poisson count), 3-panel SVG rendering & XML escaping |
| `boundaries_and_diagnostics_test.mbt` | 17 | Single-frame `T=1` & `N=1` inference/EM fit across all 4 models, long `T=1200` sequences (`log P < -1500` zero underflow), left-to-right Bakis structural zero preservation, multi-sequence `lengths` EM monotonicity, near-singular collinear covariance jitter recovery (Full/Tied Gaussian & GMM), extreme `1e6` offset & `1e-6`/`1e6` scaling immunity, JSON UTF-8 BOM + CRLF invariance, zero-panic constructor & low-level API dimension safety, fail-closed unknown JSON key / declared dimension mismatch / 32-bit integer overflow / unknown `params` flag rejection, lossless `UInt64` seed (`> 2^31` & `> 2^53`) JSON round-trip, fail-closed non-finite EM monotonicity & empty audit rejection, `select_best_*` range validation & `HmmWorkload::validate` mismatch rejection, zero-`NaN` SVG safety with LL/BIC badge |
| `comprehensive_hmm_test.mbt` | 10 | 1-state degenerate HMM closed-form exactness, high-dimensional 5D Full GaussianHMM Cholesky EM, large-count PoissonHMM (`k > 80`) MLE vs Gamma MAP shrinkage, Gaussian Bayesian MAP priors & GMM `weights_prior`, stationary & `predict_proba` consistency, causal online `filter_proba` prefix invariance + `predict_next_state_proba`, real-world **USGS 1900–2006 Major Earthquakes** $N=1..4$ BIC selection (`BIC(N=1)=788.51 → BIC(N=3)=708.46`), real-world **Yellowstone Old Faithful Geyser** ($T=272$, 2D, W. Härdle 1991) BIC selection (`BIC(N=1)=2607.62 → BIC(N=2)=2265.08`, asymmetric $P(\text{Long}\mid\text{Short})=0.9382$), automated `select_best_*` across all 4 models & `HmmWorkload::validate` across all 7 built-in benchmarks, and deterministic multi-restart `fit_best` |
| `README.mbt.md` | 6 | Executable `mbt check` documentation tests covering `CategoricalHMM`, `GaussianHMM`, `PoissonHMM`, `GMMHMM`, JSON round-trip, `HmmAuditCertificate`, offline SVG rendering, real-world USGS Earthquakes BIC selection + causal `filter_proba`, and real-world Old Faithful Geyser automated `select_best_gaussian` + `HmmWorkload::validate` |

---

## 4. Release Performance Benchmarks

Measured via [`tools/bench_perf.py`](tools/bench_perf.py) under `moonc v1.0.0-rc3+59b6157b9` (median of 5 end-to-end release CLI process invocations per workload on Windows x64, including process startup, full EM training, decoding, conservation audits, and JSON/SVG serialization):

| Workload | JS Release (ms) | Wasm-GC Release (ms) | Native Release (ms) |
| --- | :---: | :---: | :---: |
| `cmd/main` (6 workloads incl. USGS & Old Faithful BIC sweep) | `226.02` | `126.05` | `156.78` |
| `cmd/audit_suite` (12 configs incl. GMM-4, USGS & Old Faithful) | `95.27` | `53.18` | **`21.47`** |
| `cmd/render_svg` (3-regime 2D Full Gaussian EM + 3-panel SVG) | `92.70` | `40.34` | **`19.36`** |

---

## 5. Production CI, Packaging & Consumer Gates

Every push and pull request enforces these gates in [`.github/workflows/ci.yml`](.github/workflows/ci.yml):

1. **Compiler Floor Gate ([`tools/check-moonc-version.py`](tools/check-moonc-version.py))**: Hard-enforces `moonc >= 1.0.0-rc3`.
2. **Formatting & Public API Snapshot**: `moon fmt --check` and `moon info --target wasm-gc` + `git diff --exit-code -- '*.mbti'`.
3. **Zero-Warning Multi-Target Typecheck, Debug & `--release` Tests & Release Builds**: `moon check --target all --deny-warn`, 52 tests across `js`/`wasm-gc`/`native` in both debug and `--release` modes with `--deny-warn`, and release builds on all 3 targets.
4. **Mooncakes Package & 9-Mutant Gate ([`tools/verify-package.py`](tools/verify-package.py) + [`tools/ci-package.py`](tools/ci-package.py))**: Builds the publishable `.zip` via `moon package --list`, verifies byte-for-byte match of all MoonBit sources & required files (including `selection.mbt`, `examples/usgs_earthquakes_poisson.json`, and `examples/old_faithful_gaussian_full.json`), verifies verbatim OSI Apache-2.0 `LICENSE` SHA-256 and `NOTICE` upstream BSD-3-Clause attribution, and confirms 9 adversarial mutated archives are all rejected.
5. **Hardened Node.js CLI Contract Suite ([`tools/ci-consumers.py`](tools/ci-consumers.py))**: **39 real subprocess checks** exercising versioned `"schema": "moonbit.hmm.v1"`, all **9 subcommands** (`validate`, `score`, `filter`, `decode` Viterbi/MAP, `fit`, `select`, `sample`, `audit`, `svg --fit`), both real-world datasets (USGS Earthquakes & Yellowstone Old Faithful), fail-closed rejection of unknown JSON keys / mismatched `n_components` / invalid `fit_options.params` / invalid `select` flags, `--stdin` (with and without `-`), UTF-8 BOM stripping, empty stdin & invalid UTF-8 rejection, `--out` + `--exclusive` atomic publish & collision refusal, Unicode/CJK directory paths & cross-CWD invocation, and deterministic exit codes (`0` / `2` / `3`).
6. **Standalone External Public-Package Consumer ([`examples/public_consumer`](examples/public_consumer) via [`tools/ci-public-consumer.py`](tools/ci-public-consumer.py))**: Imports `"leizhengyu2778/hmm@0.2.3"` inside an isolated `moon work` workspace and verifies exact parity across `js`, `wasm-gc`, and `native` (`svg = 10,135 B`, causal `filter_proba`, and all 4 fitted models certified with `< 1e-10` cross-backend drift).

---

## 6. Explicit Compatibility Scope & Non-Goals

- **In Scope (Faithful Port of `hmmlearn` Core Models & Algorithms)**:
  - Numerically stable log-space Forward, Backward, causal online filtering (`filter_proba`, `predict_next_state_proba`), Posterior $\gamma_t(i)$, Expected Transition Counts $\xi_t(i, j)$, Viterbi decoding, MAP decoding, deterministic multi-restart `fit_best`, multi-sequence `lengths` batching, stationary distribution, AIC/BIC.
  - `CategoricalHMM` (with Dirichlet `emissionprob_prior`, `min_prob` floor, selective `params` freezing), `GaussianHMM` (all 4 covariance types: `Spherical`, `Diag`, `Full`, `Tied` + K-means++ init + `min_covar` + conjugate priors), `PoissonHMM` (exact Lanczos `lgamma` / `log_factorial`, Knuth + Hörmann PTRS sampling, Gamma prior), and `GMMHMM` (all 4 covariance types, 2-level K-means++ init, mixture responsibilities).
  - Independent `HmmAuditCertificate`, strict JSON round-trip codec, and offline 3-panel SVG dashboard.
- **Documented Mathematical Clarification**:
  - `GMMHMM::n_free_params()` uses the exact free-parameter count `nc * (nm - 1)` for mixture weights (one `(nm - 1)`-simplex per hidden state), whereas upstream `hmmlearn 0.3.3` `_emissions.py` computes `nm - 1`. All other models (`CategoricalHMM`, `GaussianHMM`, `PoissonHMM`) match `hmmlearn 0.3.3` AIC/BIC identically.
- **Out of Scope (Explicit Non-Goals)**:
  - Variational Bayes HMM (`VariationalCategoricalHMM` / `VariationalGaussianHMM` from `hmmlearn.vhmm`), `MultinomialHMM` multi-trial count vectors, GPU/CUDA acceleration, and continuous-time Markov processes.

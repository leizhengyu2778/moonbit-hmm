# MoonBit HMM (`leizhengyu2778/hmm`)

> **A faithful, zero-dependency pure MoonBit 1.0 port of [`hmmlearn/hmmlearn`](https://github.com/hmmlearn/hmmlearn) (BSD-3-Clause)** — implementing `CategoricalHMM`, `GaussianHMM` (`Spherical`/`Diag`/`Full`/`Tied`), `PoissonHMM`, and `GMMHMM` with log-space inference, Baum-Welch EM, auditable probability-conservation certificates, strict JSON round-trip, offline SVG visualization, and full `js` / `wasm-gc` / `native` parity.

[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Mooncakes](https://img.shields.io/badge/mooncakes.io-leizhengyu2778%2Fhmm-orange.svg)](https://mooncakes.io/docs/leizhengyu2778/hmm)
[![MoonBit](https://img.shields.io/badge/moonc-%3E%3D1.0.0--rc3-purple.svg)](tools/check-moonc-version.py)
[![Targets](https://img.shields.io/badge/targets-js%20%7C%20wasm--gc%20%7C%20native-brightgreen.svg)](.github/workflows/ci.yml)

---

## Feature Matrix

| Model Family | Covariance / Emission Support | Inference & Decoding | Training & Model Selection | Conservation Audit & Export |
| --- | --- | --- | --- | --- |
| **`CategoricalHMM`** | Discrete symbols (`K` categories), Dirichlet prior & `min_prob`, structural zeros | `score`, `score_samples`, `filter_proba`, `predict_next_state_proba`, `Viterbi`, `MAP`, `stationary_distribution` | Baum-Welch EM (`params` freezing, multi-seq `lengths`), multi-restart `fit_best`, `select_best_categorical` (AIC/BIC) | `HmmAuditCertificate`, fail-closed JSON, 3-panel SVG, JS/Wasm-GC/Native |
| **`GaussianHMM`** | Multivariate `D`-dim continuous: **`Spherical`**, **`Diag`**, **`Full`**, **`Tied`** (`min_covar` SPD + priors) | `score`, `score_samples`, `filter_proba`, `predict_next_state_proba`, `Viterbi`, `MAP`, `stationary_distribution` | K-means++ init, Baum-Welch EM (`lengths`), `fit_best`, `select_best_gaussian` (AIC/BIC) | `HmmAuditCertificate` (Cholesky SPD), JSON, 3-panel SVG, JS/Wasm-GC/Native |
| **`PoissonHMM`** | Multivariate `D`-dim non-negative integer counts, exact $\ln(k!)$ + Lanczos `lgamma`, Gamma prior | `score`, `score_samples`, `filter_proba`, `predict_next_state_proba`, `Viterbi`, `MAP`, `stationary_distribution` | Baum-Welch EM (`lengths`), Knuth + Hörmann PTRS sampling, `fit_best`, `select_best_poisson` (AIC/BIC) | `HmmAuditCertificate`, JSON, 3-panel SVG, JS/Wasm-GC/Native |
| **`GMMHMM`** | $M$ Gaussian mixtures/state across **`Spherical`**, **`Diag`**, **`Full`**, **`Tied`** + `weights_prior` | `score`, `score_samples`, `filter_proba`, `predict_next_state_proba`, `Viterbi`, `MAP`, `stationary_distribution` | 2-level K-means++ init, Baum-Welch EM (`lengths`), `fit_best`, `select_best_gmm` (AIC/BIC) | `HmmAuditCertificate` (Cholesky SPD), JSON, 3-panel SVG, JS/Wasm-GC/Native |

---

## Highlights

- **Pure MoonBit 1.0, Zero External Runtime Dependencies**: Depends exclusively on `moonbitlang/core`, zero C FFI, compiling cleanly with `--deny-warn` across **JavaScript (`js`)**, **WebAssembly GC (`wasm-gc`)**, and **Native (`native`)**.
- **Numerically Stable Log-Space Inference Core (`math_util.mbt`, `core.mbt`)**:
  - Underflow-free `logsumexp`, `logaddexp`, `log_normalize`, exact Cholesky decomposition & symmetric positive-definite inverse/log-determinant, Lanczos `lgamma` & exact `log_factorial`, stationary left-eigenvector solver, deterministic SplitMix64 + Box-Muller + Knuth/Hörmann PTRS Poisson sampler, and deterministic K-means++ clustering.
  - Exact log-space **Forward**, **Backward**, **Causal Online Filtering $P(z_t \mid x_{0:t})$ (`filter_proba`, `predict_next_state_proba`)**, **State Posteriors $\gamma_t(i)$**, **Pairwise Transition Marginals $\xi_t(i, j)$**, **Viterbi** decoding, **MAP** decoding, deterministic multi-restart **`fit_best`**, automated AIC/BIC hidden-state selection (**`select_best_*`**), and multi-sequence `lengths` batching (verified on $T = 1{,}200$ sequences with $\log P(X) < -1{,}500$).
- **All Four Core `hmmlearn` Model Families + Two Real-World Scientific Benchmarks**:
  - `CategoricalHMM`: discrete symbols, Dirichlet prior & `min_prob` smoothing, selective parameter freezing (`params`), structural-zero preservation (left-to-right Bakis chains), `score`/`score_samples`/`filter_proba`/`decode`/`predict`/`predict_proba`/`fit`/`fit_best`/`sample`/`aic`/`bic`.
  - `GaussianHMM`: multivariate continuous observations across **all 4 covariance parameterizations** (`Spherical`, `Diag`, `Full`, `Tied`), `min_covar` SPD regularization, K-means++ initialization, conjugate priors, and real-world **Yellowstone Old Faithful Geyser ($T=272$, 2D, W. Härdle 1991)** BIC selection (`BIC(N=1)=2607.62 → BIC(N=2)=2265.08`, asymmetric Markov transition $P(\text{Long}\mid\text{Short})=0.9382$).
  - `PoissonHMM`: multivariate non-negative integer counts with exact $\ln(k!)$, Gamma MAP priors, exact small/large-$\lambda$ Poisson sampling, and real-world **USGS Worldwide Major Earthquakes (1900–2006, $T=107$, `17 U.S.C. § 105`)** BIC model selection (`BIC(N=1)=788.51 → BIC(N=3)=708.46`).
  - `GMMHMM`: $M$-component Gaussian Mixture emissions per state across `Spherical`, `Diag`, `Full`, and `Tied` covariances, 2-level K-means++ initialization, and log-space mixture responsibilities $\gamma_t(i, m)$.
- **Independent Probability-Conservation Audit Certificate (`HmmAuditCertificate`)**: Independently verifies $\sum_i \pi_i = 1$, $\sum_j A_{ij} = 1$, emission/weight normalization, Cholesky SPD covariance positivity, $\sum_i \gamma_t(i) = 1$, pairwise-to-marginal conservation $\sum_j \xi_t(i, j) = \gamma_t(i)$, exact Forward vs Backward total log-likelihood agreement $|\log P_{\text{fwd}} - \log P_{\text{bwd}}|$, and fail-closed Baum-Welch EM monotonicity.
- **Fail-Closed JSON Codec, Hardened Node CLI & Offline SVG Dashboard**: Strict duplicate-key- and unknown-key-rejecting JSON round-trip (`HmmWorkload::validate`, declared dimension validation & 64-bit `UInt64` seeds), zero-dependency `tools/hmm.cjs` CLI (**9 subcommands** incl. `filter` & `select`, `"schema": "moonbit.hmm.v1"`, `--stdin`, `--out`, `--exclusive` atomic publish, exit codes `0`/`2`/`3`), and self-contained 3-panel SVG visualizations (state transition graph + EM convergence curve + Viterbi decoded state ribbon + LL/BIC audit badge).
- **Machine-Precision Independent Verification**: Cross-verified across **all 12 model/covariance configurations** (all 4 `GaussianHMM` & all 4 `GMMHMM` covariances + `CategoricalHMM` + `PoissonHMM` + real-world **USGS Earthquakes** & **Yellowstone Old Faithful**) against both an independent clean-room Python + NumPy + SciPy HMM oracle (max error **`6.395e-14`** across 10 synthetic configs / **`4.547e-12`** across all 12) and real upstream **`hmmlearn 0.3.3`** in GitHub Actions CI (Run [`52561355998`](https://github.com/leizhengyu2778/moonbit-hmm/actions/runs/52561355998): `max dLL = 1.705e-13`, `max dEM_LL = 2.274e-12`), with 3-backend drift **`<= 1.137e-12`** (`0.000e+00` on Old Faithful).

---

## Installation

Add [`leizhengyu2778/hmm`](https://mooncakes.io/docs/leizhengyu2778/hmm) to your MoonBit project (requires `moonc >= 1.0.0-rc3`, verified on `moonc v1.0.0-rc3+59b6157b9`):

```bash
moon add leizhengyu2778/hmm@0.2.3
```

In your `moon.pkg`:

```moonbit
import {
  "leizhengyu2778/hmm",
}
```

See [`README.mbt.md`](README.mbt.md) for 6 executable `mbt check` API examples and [`examples/public_consumer`](examples/public_consumer/main.mbt) for a standalone external consumer module.

---

## Quick Start (MoonBit API)

```moonbit
// 1. Fit a 3-regime 2D Full-covariance GaussianHMM on financial return/volatility series
let (_, obs, _) = @hmm.benchmark_market_regimes(n_samples=180, seed=2026UL)
let template = @hmm.GaussianHMM::uniform(3, 2, covariance_type=@hmm.Full).unwrap()
let (fitted, history) = template
  .fit(
    obs,
    options=@hmm.FitOptions::default(
      n_iter=60,
      tol=1.0e-5,
      params="stmc",
      init_params="stmc",
      seed=77UL,
    ),
  )
  .unwrap()

// 2. Decode hidden regimes via Viterbi & verify probability conservation certificate
let decoded = fitted.decode(obs, algorithm=@hmm.Viterbi).unwrap()
let cert = fitted.audit(obs, history=history).unwrap()
assert_true(cert.certified && cert.covariance_spd_ok && history.monotone)

// 3. Export lossless JSON and an offline 3-panel SVG dashboard
let json_str = fitted.to_json_string()
let _restored = @hmm.GaussianHMM::from_json_string(json_str).unwrap()
let sig = Array::makei(obs.length(), fn(i) { obs[i][0] })
let svg = @hmm.render_hmm_svg(
  "3-Regime Market Switching",
  fitted.startprob,
  fitted.transmat,
  sig,
  decoded.states,
  fit_history=history,
  audit=cert,
)
```

---

## Runnable Examples & Expected Output

```bash
# Run all 4 HMM model families + real-world USGS Earthquakes & Old Faithful BIC selection
moon run cmd/main --target wasm-gc

# Emit full 12-configuration audit, causal filter & EM verification JSON
moon run cmd/audit_suite --target wasm-gc

# Generate a standalone 3-panel SVG dashboard
moon run cmd/render_svg --target wasm-gc > regimes.svg
```

Expected `cmd/main` output:

```text
=== MoonBit HMM (leizhengyu2778/hmm) — Pure MoonBit 1.0 Port of hmmlearn ===
[1] CategoricalHMM (Casino, T=160): viterbi_acc=140/160, EM_iters=60, LL=-258.83274445467396, certified=true
[2] GaussianHMM Full (Market Regimes, T=180, D=2): viterbi_acc=171/180, EM_iters=60, LL=-454.30572806764474, spd_ok=true, certified=true
[3] PoissonHMM (Server Counts, T=150, D=2): viterbi_acc=149/150, EM_iters=6, LL=-545.2559085123814, certified=true
[4] GMMHMM Full (Bimodal Telemetry, T=160, M=2, D=2): viterbi_acc=160/160, EM_iters=10, LL=-450.7758325623963, certified=true
[5] USGS Earthquakes 1900-2006 (PoissonHMM, T=107): BIC(N=1)=788.5106851654518 -> BIC(N=3)=708.4560842681439, LL=-328.52748354453144, certified=true
[6] Old Faithful Geyser (GaussianHMM Full, T=272): BIC(N=1)=2607.622500436707 -> BIC(N=2)=2265.08356347172 (best_N=3), P(Long|Short)=0.9381627023220013, certified=true
```

---

## Zero-Dependency Node.js CLI (`tools/hmm.cjs`)

First build the JS CommonJS bundle:

```bash
moon build --target js --release --deny-warn
```

Then run any subcommand (`validate`, `score`, `filter`, `decode`, `fit`, `select`, `sample`, `audit`, `svg`):

```bash
# Validate and score a workload (all JSON outputs include "schema": "moonbit.hmm.v1")
node tools/hmm.cjs validate examples/casino_categorical.json
node tools/hmm.cjs score examples/regime_gaussian_full.json

# Causal online filtering P(z_t | x_0..x_t) & 1-step-ahead forecast on USGS 1900-2006 Earthquakes
node tools/hmm.cjs filter examples/usgs_earthquakes_poisson.json

# Automated BIC hidden-state model selection on Yellowstone Old Faithful Geyser (T=272)
node tools/hmm.cjs select --min-states 1 --max-states 3 --criterion bic --restarts 3 examples/old_faithful_gaussian_full.json

# Decode with Viterbi or MAP override
node tools/hmm.cjs decode --algorithm viterbi examples/weather_categorical.json
node tools/hmm.cjs decode --algorithm map examples/weather_categorical.json

# Fit via Baum-Welch EM and atomically publish output (fails if target exists)
node tools/hmm.cjs fit --out fitted.json --exclusive examples/counts_poisson.json

# Pipe from stdin and generate a 3-panel SVG with EM convergence curve
cat examples/regime_gaussian_full.json | node tools/hmm.cjs svg --stdin --fit - market.svg

# Audit probability conservation & SPD constraints (exit 0=certified, 2=input error, 3=uncertified)
node tools/hmm.cjs audit examples/bimodal_gmm.json
```

---

## Reproducible Verification Suite

```bash
python3 tools/check-moonc-version.py             # Enforce moonc >= 1.0.0-rc3
moon fmt --check                                 # Formatting check
moon info --target wasm-gc                       # Public API .mbti check
moon check --target all --deny-warn              # Typecheck all targets
moon test --target js --deny-warn                # 52 debug tests (incl. 6 README.mbt.md mbt check)
moon test --target wasm-gc --deny-warn           # 52 debug tests on Wasm-GC
moon test --target native --deny-warn            # 52 debug tests on Native
moon test --target js --release --deny-warn      # 52 --release tests on JS
moon test --target wasm-gc --release --deny-warn # 52 --release tests on Wasm-GC
moon test --target native --release --deny-warn  # 52 --release tests on Native
moon build --target js --release --deny-warn
moon build --target wasm-gc --release --deny-warn
moon build --target native --release --deny-warn
moon package --list && python3 tools/ci-package.py   # Mooncakes archive + 9 mutant gates
python3 tools/ci-consumers.py                    # 39 Node CLI contract checks
python3 tools/ci-public-consumer.py              # External public consumer on 3 backends
python3 verification/verify_oracle.py            # 12-config SciPy (+ hmmlearn) oracle + LICENSE SHA-256
```

Detailed numerical tables, release latencies, and explicit non-goals are documented in [`VALIDATION.md`](VALIDATION.md).

---

## Architecture & Repository Layout

```text
moonbit-hmm/
├── types.mbt                  # Core errors, CovarianceType, DecodeAlgorithm, FitOptions, HmmAuditCertificate
├── math_util.mbt              # Log-space math, Cholesky SPD solver, Lanczos lgamma, SplitMix64/Box-Muller/PTRS, K-means++
├── core.mbt                   # Log-space Forward, Backward, Posteriors, Xi marginals, Viterbi, MAP, audit builder
├── categorical.mbt            # CategoricalHMM (Dirichlet/min_prob smoothing, EM, AIC/BIC, audit)
├── gaussian.mbt               # GaussianHMM (Spherical, Diag, Full, Tied covariances, K-means++, EM, audit)
├── poisson.mbt                # PoissonHMM (multivariate counts, exact log(k!), Gamma prior, EM, audit)
├── gmm.mbt                    # GMMHMM (multi-mixture Gaussians, 4 covar types, 2-level K-means++, EM, audit)
├── selection.mbt              # Automated AIC/BIC hidden-state model selection (select_best_*)
├── json_codec.mbt             # Fail-closed JSON serialization/deserialization & HmmWorkload::validate
├── svg.mbt                    # Zero-dependency 3-panel SVG renderer (graph + EM curve + Viterbi ribbon)
├── benchmarks.mbt             # 7 built-in benchmarks (5 synthetic + USGS Earthquakes & Old Faithful)
├── cmd/                       # Runnable demos: cmd/main, cmd/audit_suite, cmd/render_svg
├── js/                        # CJS foreign_library bindings exporting moonbit.hmm.v1 API
├── tools/                     # hmm.cjs CLI (9 subcommands), compiler/package/consumer/perf CI gates
├── examples/                  # 8 canonical JSON workloads (incl. USGS & Old Faithful) + public_consumer module
├── verification/              # Independent Python+NumPy+SciPy (+ upstream hmmlearn) verification oracle
└── LICENSE, NOTICE, SOURCES.md, VALIDATION.md, PROPOSAL.md, README.mbt.md
```

---

## License & Upstream Attribution

- Licensed under the **Apache License, Version 2.0** ([`LICENSE`](LICENSE)).
- Faithfully ported in clean-room pure MoonBit 1.0 from **`hmmlearn/hmmlearn`** (`https://github.com/hmmlearn/hmmlearn`, v0.3.3, **BSD-3-Clause License**). Complete upstream copyright and verbatim BSD-3-Clause license notice are preserved in [`NOTICE`](NOTICE) and detailed in [`SOURCES.md`](SOURCES.md).

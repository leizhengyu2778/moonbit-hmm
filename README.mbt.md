# MoonBit HMM Executable Public API Guide (`README.mbt.md`)

- **Mooncakes Package**: [`leizhengyu2778/hmm`](https://mooncakes.io/docs/leizhengyu2778/hmm) (`moon add leizhengyu2778/hmm@0.2.3`, requires `moonc >= 1.0.0-rc3`)
- **Feature Matrix**: `CategoricalHMM` (discrete) · `GaussianHMM` (`Spherical`/`Diag`/`Full`/`Tied`) · `PoissonHMM` (multivariate counts) · `GMMHMM` (`Spherical`/`Diag`/`Full`/`Tied`) · Log-Space Forward/Backward · Causal Online Filtering (`filter_proba` / `predict_next_state_proba`) · Viterbi & MAP · Baum-Welch EM & `fit_best` · Automated AIC/BIC Selection (`select_best_*`) · `HmmAuditCertificate` · Strict JSON Round-Trip (`HmmWorkload::validate`) · 3-Panel Offline SVG

All code examples below are executable MoonBit documentation tests (`mbt check`) compiled and run automatically by `moon test` (debug and `--release`) across JavaScript (`js`), WebAssembly GC (`wasm-gc`), and Native (`native`).

## 1. CategoricalHMM: Dishonest Casino Inference, Baum-Welch EM, JSON Round-Trip & Audit

```mbt check
///|
test "readme categorical hmm casino fit, decode, json round-trip, and audit" {
  let (casino, obs, _) = @hmm.benchmark_casino(n_samples=100, seed=42UL)
  let ll = casino.score(obs).unwrap()
  let vit = casino.decode(obs, algorithm=@hmm.Viterbi).unwrap()
  assert_eq(vit.states.length(), 100)
  assert_true(vit.log_prob <= ll + 1.0e-12)

  // Lossless JSON serialization round-trip with strict schema validation
  let rt = @hmm.CategoricalHMM::from_json_string(casino.to_json_string()).unwrap()
  assert_true((rt.score(obs).unwrap() - ll).abs() < 1.0e-12)

  // Baum-Welch EM fit + independent probability-conservation certificate
  let tpl = @hmm.CategoricalHMM::uniform(2, 6, min_prob=1.0e-6).unwrap()
  let (fitted, hist) = tpl
    .fit(
      obs,
      options=@hmm.FitOptions::default(
        n_iter=40,
        tol=1.0e-5,
        params="ste",
        init_params="ste",
        seed=42UL,
      ),
    )
    .unwrap()
  assert_true(hist.monotone)
  let cert = fitted.audit(obs, history=hist).unwrap()
  assert_true(cert.certified)
  assert_true(cert.forward_backward_logprob_error < 1.0e-10)
}
```

## 2. GaussianHMM: Multi-Regime Financial Switching Across Full, Diag, Spherical & Tied Covariances

```mbt check
///|
test "readme gaussian hmm multi-regime switching and spd audit" {
  let (_, obs, _) = @hmm.benchmark_market_regimes(n_samples=120, seed=2026UL)
  let tpl = @hmm.GaussianHMM::uniform(3, 2, covariance_type=@hmm.Full).unwrap()
  let (fitted, hist) = tpl
    .fit(
      obs,
      options=@hmm.FitOptions::default(
        n_iter=40,
        tol=1.0e-5,
        params="stmc",
        init_params="stmc",
        seed=77UL,
      ),
    )
    .unwrap()
  assert_true(hist.monotone)
  let cert = fitted.audit(obs, history=hist).unwrap()
  assert_true(cert.certified && cert.covariance_spd_ok)
  assert_true(cert.max_xi_marginal_error < 1.0e-10)
}
```

## 3. PoissonHMM: Multivariate Event-Count Bursts & Model Selection (AIC / BIC)

```mbt check
///|
test "readme poisson hmm count bursts, em recovery, and aic/bic" {
  let (truth, obs, _) = @hmm.benchmark_sensor_counts(n_samples=100, seed=99UL)
  let aic = truth.aic(obs).unwrap()
  let bic = truth.bic(obs).unwrap()
  assert_true(bic > aic)

  let tpl = @hmm.PoissonHMM::uniform(3, 2).unwrap()
  let (fitted, hist) = tpl
    .fit(
      obs,
      options=@hmm.FitOptions::default(
        n_iter=40,
        tol=1.0e-5,
        params="stl",
        init_params="stl",
        seed=99UL,
      ),
    )
    .unwrap()
  assert_true(hist.monotone)
  assert_true(fitted.audit(obs, history=hist).unwrap().certified)
}
```

## 4. GMMHMM & Offline 3-Panel SVG Dashboard Visualization

```mbt check
///|
test "readme gmm hmm bimodal switching and offline svg dashboard" {
  let (_, obs, _) = @hmm.benchmark_bimodal_gmm(n_samples=100, seed=314UL)
  let tpl = @hmm.GMMHMM::uniform(2, 2, 2, covariance_type=@hmm.Full).unwrap()
  let (fitted, hist) = tpl
    .fit(
      obs,
      options=@hmm.FitOptions::default(
        n_iter=30,
        tol=1.0e-5,
        params="stmcw",
        init_params="stmcw",
        seed=123UL,
      ),
    )
    .unwrap()
  let dec = fitted.decode(obs).unwrap()
  let cert = fitted.audit(obs, history=hist).unwrap()
  assert_true(cert.certified)

  let wl : @hmm.HmmWorkload = {
    title: "Bimodal Telemetry Switching (GMMHMM)",
    model: @hmm.Gmm(fitted),
    observations: @hmm.ContinuousObs(obs),
    lengths: None,
    algorithm: @hmm.Viterbi,
    state_labels: ["Regime A", "Regime B"],
    fit_options: @hmm.FitOptions::default(params="stmcw"),
  }
  let svg = @hmm.render_workload_svg(
    wl,
    dec.states,
    fit_history=hist,
    audit=cert,
  )
  assert_true(svg.has_prefix("<svg "))
  assert_true(svg.contains("AUDIT CERTIFIED"))
}
```

## 5. Real-World USGS Earthquakes (1900–2006): Multi-Restart `fit_best`, BIC Model Selection & Causal Online Filtering

```mbt check
///|
test "readme usgs earthquakes model selection and causal online filtering" {
  let (_, obs) = @hmm.benchmark_usgs_earthquakes()
  assert_eq(obs.length(), 107)
  let (m1, _) = @hmm.PoissonHMM::uniform(1, 1)
    .unwrap()
    .fit_best(obs, n_restarts=2)
    .unwrap()
  let (m3, hist3) = @hmm.PoissonHMM::uniform(3, 1)
    .unwrap()
    .fit_best(
      obs,
      n_restarts=4,
      options=@hmm.FitOptions::default(
        n_iter=60,
        tol=1.0e-6,
        params="stl",
        init_params="stl",
        seed=100UL,
      ),
    )
    .unwrap()
  assert_true(m3.bic(obs).unwrap() < m1.bic(obs).unwrap() - 25.0)
  assert_true(m3.audit(obs, history=hist3).unwrap().certified)

  // Causal online filtering P(z_t | x_0..x_t) & 1-step-ahead regime forecast
  let filtered = m3.filter_proba(obs).unwrap()
  let next_state = @hmm.predict_next_state_proba(filtered[106], m3.transmat).unwrap()
  assert_true(
    (next_state[0] + next_state[1] + next_state[2] - 1.0).abs() < 1.0e-12,
  )
}
```

## 6. Real-World Yellowstone Old Faithful Geyser (T=272): Automated BIC Model Selection (`select_best_gaussian`)

```mbt check
///|
test "readme old faithful automated bic selection and workload validation" {
  let wl = @hmm.load_benchmark("old_faithful").unwrap()
  assert_true(wl.validate() is Ok(_))
  let (_, obs) = @hmm.benchmark_old_faithful()
  let (best, hist, report) = @hmm.select_best_gaussian(
    obs,
    covariance_type=@hmm.Full,
    min_components=1,
    max_components=3,
    criterion=@hmm.Bic,
    n_restarts=3,
  ).unwrap()
  assert_true(report.best_n_components >= 2)
  assert_true(report.candidates[1].bic < report.candidates[0].bic - 340.0)
  assert_true(best.audit(obs, history=hist).unwrap().certified)
}
```

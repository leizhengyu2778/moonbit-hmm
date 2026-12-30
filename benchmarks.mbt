///|
/// Built-in benchmark 1: Classic 2-state Occasionally Dishonest Casino (`CategoricalHMM`).
/// States: 0 = Fair die (uniform 1..6), 1 = Loaded die (50% face 6).
/// Clamps `n_samples` to `>= 1` so benchmark generation never panics.
pub fn benchmark_casino(
  n_samples~ : Int32 = 120,
  seed~ : UInt64 = 42UL,
) -> (CategoricalHMM, Array[Int32], Array[Int32]) {
  let safe_n = n_samples.max(1)
  let model : CategoricalHMM = {
    n_components: 2,
    n_features: 6,
    startprob: [0.5, 0.5],
    transmat: [[0.95, 0.05], [0.10, 0.90]],
    emissionprob: [
      [1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0],
      [0.1, 0.1, 0.1, 0.1, 0.1, 0.5],
    ],
    emissionprob_prior: 1.0,
    min_prob: 0.0,
  }
  let (obs, states) = match model.sample(safe_n, seed~) {
    Ok(pair) => pair
    Err(_) => (Array::make(safe_n, 0), Array::make(safe_n, 0))
  }
  (model, obs, states)
}

///|
/// Built-in benchmark 2: 3-state Weather-Activity Chain (`CategoricalHMM`).
/// States: 0 = Sunny, 1 = Cloudy, 2 = Rainy; Symbols: 0 = Walk, 1 = Shop, 2 = Clean.
/// Clamps `n_samples` to `>= 1` so benchmark generation never panics.
pub fn benchmark_weather(
  n_samples~ : Int32 = 90,
  seed~ : UInt64 = 7UL,
) -> (CategoricalHMM, Array[Int32], Array[Int32]) {
  let safe_n = n_samples.max(1)
  let model : CategoricalHMM = {
    n_components: 3,
    n_features: 3,
    startprob: [0.5, 0.3, 0.2],
    transmat: [[0.70, 0.20, 0.10], [0.25, 0.50, 0.25], [0.15, 0.25, 0.60]],
    emissionprob: [[0.70, 0.20, 0.10], [0.35, 0.45, 0.20], [0.10, 0.30, 0.60]],
    emissionprob_prior: 1.0,
    min_prob: 0.0,
  }
  let (obs, states) = match model.sample(safe_n, seed~) {
    Ok(pair) => pair
    Err(_) => (Array::make(safe_n, 0), Array::make(safe_n, 0))
  }
  (model, obs, states)
}

///|
/// Built-in benchmark 3: 3-regime 2D Financial Returns & Volatility Switching (`GaussianHMM`, `Full`).
/// States: 0 = Bull, 1 = Neutral, 2 = Crisis (negative return + high volatility + negative correlation).
/// Clamps `n_samples` to `>= 1` so benchmark generation never panics.
pub fn benchmark_market_regimes(
  n_samples~ : Int32 = 180,
  seed~ : UInt64 = 2026UL,
) -> (GaussianHMM, Array[Array[Double]], Array[Int32]) {
  let safe_n = n_samples.max(1)
  let model : GaussianHMM = {
    n_components: 3,
    n_features: 2,
    covariance_type: Full,
    startprob: [0.55, 0.30, 0.15],
    transmat: [[0.92, 0.06, 0.02], [0.08, 0.84, 0.08], [0.03, 0.12, 0.85]],
    means: [[1.2, 0.8], [0.05, 1.6], [-2.1, 3.8]],
    covars: FullCov([
      [[0.35, -0.05], [-0.05, 0.18]],
      [[0.55, -0.10], [-0.10, 0.35]],
      [[1.40, -0.45], [-0.45, 0.90]],
    ]),
    min_covar: 1.0e-3,
    means_prior: 0.0,
    means_weight: 0.0,
    covars_prior: 0.0,
    covars_weight: 0.0,
  }
  let (obs, states) = match model.sample(safe_n, seed~) {
    Ok(pair) => pair
    Err(_) =>
      (Array::makei(safe_n, fn(_) { [0.0, 0.0] }), Array::make(safe_n, 0))
  }
  (model, obs, states)
}

///|
/// Built-in benchmark 4: 3-state 2D Server Traffic / Error Count Bursts (`PoissonHMM`).
/// States: 0 = Idle, 1 = Nominal, 2 = Traffic Spike.
/// Clamps `n_samples` to `>= 1` so benchmark generation never panics.
pub fn benchmark_sensor_counts(
  n_samples~ : Int32 = 150,
  seed~ : UInt64 = 99UL,
) -> (PoissonHMM, Array[Array[Int32]], Array[Int32]) {
  let safe_n = n_samples.max(1)
  let model : PoissonHMM = {
    n_components: 3,
    n_features: 2,
    startprob: [0.5, 0.35, 0.15],
    transmat: [[0.88, 0.10, 0.02], [0.12, 0.78, 0.10], [0.05, 0.20, 0.75]],
    lambdas: [[2.0, 0.4], [10.0, 2.0], [28.0, 9.5]],
    lambdas_prior: 0.0,
    lambdas_weight: 0.0,
    min_lambda: 1.0e-6,
  }
  let (obs, states) = match model.sample(safe_n, seed~) {
    Ok(pair) => pair
    Err(_) => (Array::makei(safe_n, fn(_) { [0, 0] }), Array::make(safe_n, 0))
  }
  (model, obs, states)
}

///|
/// Built-in benchmark 5: 2-state, 2-mixture Bimodal Sensor Telemetry (`GMMHMM`, `Full`).
/// Clamps `n_samples` to `>= 1` so benchmark generation never panics.
pub fn benchmark_bimodal_gmm(
  n_samples~ : Int32 = 160,
  seed~ : UInt64 = 314UL,
) -> (GMMHMM, Array[Array[Double]], Array[Int32]) {
  let safe_n = n_samples.max(1)
  let model : GMMHMM = {
    n_components: 2,
    n_mix: 2,
    n_features: 2,
    covariance_type: Full,
    startprob: [0.55, 0.45],
    transmat: [[0.90, 0.10], [0.12, 0.88]],
    weights: [[0.60, 0.40], [0.35, 0.65]],
    means: [[[-2.5, -1.5], [-1.0, 2.0]], [[2.8, -1.2], [4.2, 2.4]]],
    covars: GmmFullCov([
      [[[0.45, 0.12], [0.12, 0.40]], [[0.35, -0.08], [-0.08, 0.42]]],
      [[[0.50, 0.15], [0.15, 0.45]], [[0.42, -0.10], [-0.10, 0.50]]],
    ]),
    min_covar: 1.0e-3,
    weights_prior: 1.0,
  }
  let (obs, states) = match model.sample(safe_n, seed~) {
    Ok(pair) => pair
    Err(_) =>
      (Array::makei(safe_n, fn(_) { [0.0, 0.0] }), Array::make(safe_n, 0))
  }
  (model, obs, states)
}

///|
/// Built-in benchmark 6 (Real-World Public-Domain Scientific Dataset):
/// U.S. Geological Survey (USGS) Worldwide Major Earthquakes (Magnitude >= 7.0)
/// annual counts from 1900 to 2006 (T = 107 years).
/// Public Domain under 17 U.S.C. § 105 (U.S. Federal Government observational record;
/// canonical PoissonHMM series from Zucchini, MacDonald & Langrock Ch. 1 and hmmlearn).
pub fn benchmark_usgs_earthquakes() -> (PoissonHMM, Array[Array[Int32]]) {
  let raw_counts : Array[Int32] = [
    13, 14, 8, 10, 16, 26, 32, 27, 18, 32, 36, 24, 22, 23, 22, 18, 25, 21, 21, 14,
    8, 11, 14, 23, 18, 17, 19, 20, 22, 19, 13, 26, 13, 14, 22, 24, 21, 22, 26, 21,
    23, 24, 27, 41, 31, 27, 35, 26, 28, 36, 39, 21, 17, 22, 17, 19, 15, 34, 10, 15,
    22, 18, 15, 20, 15, 22, 19, 16, 30, 27, 29, 23, 20, 16, 21, 21, 25, 16, 18, 15,
    18, 14, 10, 15, 8, 15, 6, 11, 8, 7, 18, 16, 13, 12, 13, 20, 15, 16, 12, 18, 15,
    16, 13, 15, 16, 11, 11,
  ]
  let obs : Array[Array[Int32]] = Array::makei(raw_counts.length(), fn(i) {
    [raw_counts[i]]
  })
  let model : PoissonHMM = {
    n_components: 3,
    n_features: 1,
    startprob: [0.5, 0.3, 0.2],
    transmat: [[0.85, 0.12, 0.03], [0.10, 0.80, 0.10], [0.05, 0.15, 0.80]],
    lambdas: [[13.0], [20.0], [30.0]],
    lambdas_prior: 0.0,
    lambdas_weight: 0.0,
    min_lambda: 1.0e-6,
  }
  (model, obs)
}

///|
/// Built-in benchmark 7 (Real-World Empirical Physical Continuous Bivariate Dataset):
/// Yellowstone Old Faithful Geyser eruptions (eruption duration in minutes,
/// waiting time to next eruption in minutes; T = 272 observations tabulated in
/// W. Härdle 1991, "Smoothing Techniques: With Implementation in S", distinct from
/// Azzalini & Bowman 1990's 299-observation series). Freshly encoded uncopyrightable
/// empirical physical measurements (no third-party/GPL code or docs copied).
pub fn benchmark_old_faithful() -> (GaussianHMM, Array[Array[Double]]) {
  let obs : Array[Array[Double]] = [
    [3.6, 79.0],
    [1.8, 54.0],
    [3.333, 74.0],
    [2.283, 62.0],
    [4.533, 85.0],
    [2.883, 55.0],
    [4.7, 88.0],
    [3.6, 85.0],
    [1.95, 51.0],
    [4.35, 85.0],
    [1.833, 54.0],
    [3.917, 84.0],
    [4.2, 78.0],
    [1.75, 47.0],
    [4.7, 83.0],
    [2.167, 52.0],
    [1.75, 62.0],
    [4.8, 84.0],
    [1.6, 52.0],
    [4.25, 79.0],
    [1.8, 51.0],
    [1.75, 47.0],
    [3.45, 78.0],
    [3.067, 69.0],
    [4.533, 74.0],
    [3.6, 83.0],
    [1.967, 55.0],
    [4.083, 76.0],
    [3.85, 78.0],
    [4.433, 79.0],
    [4.3, 73.0],
    [4.467, 77.0],
    [3.367, 66.0],
    [4.033, 80.0],
    [3.833, 74.0],
    [2.017, 52.0],
    [1.867, 48.0],
    [4.833, 80.0],
    [1.833, 59.0],
    [4.783, 90.0],
    [4.35, 80.0],
    [1.883, 58.0],
    [4.567, 84.0],
    [1.75, 58.0],
    [4.533, 73.0],
    [3.317, 83.0],
    [3.833, 64.0],
    [2.1, 53.0],
    [4.633, 82.0],
    [2.0, 59.0],
    [4.8, 75.0],
    [4.716, 90.0],
    [1.833, 54.0],
    [4.833, 80.0],
    [1.733, 54.0],
    [4.883, 83.0],
    [3.717, 71.0],
    [1.667, 64.0],
    [4.567, 77.0],
    [4.317, 81.0],
    [2.233, 59.0],
    [4.5, 84.0],
    [1.75, 48.0],
    [4.8, 82.0],
    [1.817, 60.0],
    [4.4, 92.0],
    [4.167, 78.0],
    [4.7, 78.0],
    [2.067, 65.0],
    [4.7, 73.0],
    [4.033, 82.0],
    [1.967, 56.0],
    [4.5, 79.0],
    [4.0, 71.0],
    [1.983, 62.0],
    [5.067, 76.0],
    [2.017, 60.0],
    [4.567, 78.0],
    [3.883, 76.0],
    [3.6, 83.0],
    [4.133, 75.0],
    [4.333, 82.0],
    [4.1, 70.0],
    [2.633, 65.0],
    [4.067, 73.0],
    [4.933, 88.0],
    [3.95, 76.0],
    [4.517, 80.0],
    [2.167, 48.0],
    [4.0, 86.0],
    [2.2, 60.0],
    [4.333, 90.0],
    [1.867, 50.0],
    [4.817, 78.0],
    [1.833, 63.0],
    [4.3, 72.0],
    [4.667, 84.0],
    [3.75, 75.0],
    [1.867, 51.0],
    [4.9, 82.0],
    [2.483, 62.0],
    [4.367, 88.0],
    [2.1, 49.0],
    [4.5, 83.0],
    [4.05, 81.0],
    [1.867, 47.0],
    [4.7, 84.0],
    [1.783, 52.0],
    [4.85, 86.0],
    [3.683, 81.0],
    [4.733, 75.0],
    [2.3, 59.0],
    [4.9, 89.0],
    [4.417, 79.0],
    [1.7, 59.0],
    [4.633, 81.0],
    [2.317, 50.0],
    [4.6, 85.0],
    [1.817, 59.0],
    [4.417, 87.0],
    [2.617, 53.0],
    [4.067, 69.0],
    [4.25, 77.0],
    [1.967, 56.0],
    [4.6, 88.0],
    [3.767, 81.0],
    [1.917, 45.0],
    [4.5, 82.0],
    [2.267, 55.0],
    [4.65, 90.0],
    [1.867, 45.0],
    [4.167, 83.0],
    [2.8, 56.0],
    [4.333, 89.0],
    [1.833, 46.0],
    [4.383, 82.0],
    [1.883, 51.0],
    [4.933, 86.0],
    [2.033, 53.0],
    [3.733, 79.0],
    [4.233, 81.0],
    [2.233, 60.0],
    [4.533, 82.0],
    [4.817, 77.0],
    [4.333, 76.0],
    [1.983, 59.0],
    [4.633, 80.0],
    [2.017, 49.0],
    [5.1, 96.0],
    [1.8, 53.0],
    [5.033, 77.0],
    [4.0, 77.0],
    [2.4, 65.0],
    [4.6, 81.0],
    [3.567, 71.0],
    [4.0, 70.0],
    [4.5, 81.0],
    [4.083, 93.0],
    [1.8, 53.0],
    [3.967, 89.0],
    [2.2, 45.0],
    [4.15, 86.0],
    [2.0, 58.0],
    [3.833, 78.0],
    [3.5, 66.0],
    [4.583, 76.0],
    [2.367, 63.0],
    [5.0, 88.0],
    [1.933, 52.0],
    [4.617, 93.0],
    [1.917, 49.0],
    [2.083, 57.0],
    [4.583, 77.0],
    [3.333, 68.0],
    [4.167, 81.0],
    [4.333, 81.0],
    [4.5, 73.0],
    [2.417, 50.0],
    [4.0, 85.0],
    [4.167, 74.0],
    [1.883, 55.0],
    [4.583, 77.0],
    [4.25, 83.0],
    [3.767, 83.0],
    [2.033, 51.0],
    [4.433, 78.0],
    [4.083, 84.0],
    [1.833, 46.0],
    [4.417, 83.0],
    [2.183, 55.0],
    [4.8, 81.0],
    [1.833, 57.0],
    [4.8, 76.0],
    [4.1, 84.0],
    [3.966, 77.0],
    [4.233, 81.0],
    [3.5, 87.0],
    [4.366, 77.0],
    [2.25, 51.0],
    [4.667, 78.0],
    [2.1, 60.0],
    [4.35, 82.0],
    [4.133, 91.0],
    [1.867, 53.0],
    [4.6, 78.0],
    [1.783, 46.0],
    [4.367, 77.0],
    [3.85, 84.0],
    [1.933, 49.0],
    [4.5, 83.0],
    [2.383, 71.0],
    [4.7, 80.0],
    [1.867, 49.0],
    [3.833, 75.0],
    [3.417, 64.0],
    [4.233, 76.0],
    [2.4, 53.0],
    [4.8, 94.0],
    [2.0, 55.0],
    [4.15, 76.0],
    [1.867, 50.0],
    [4.267, 82.0],
    [1.75, 54.0],
    [4.483, 75.0],
    [4.0, 78.0],
    [4.117, 79.0],
    [4.083, 78.0],
    [4.267, 78.0],
    [3.917, 70.0],
    [4.55, 79.0],
    [4.083, 70.0],
    [2.417, 54.0],
    [4.183, 86.0],
    [2.217, 50.0],
    [4.45, 90.0],
    [1.883, 54.0],
    [1.85, 54.0],
    [4.283, 77.0],
    [3.95, 79.0],
    [2.333, 64.0],
    [4.15, 75.0],
    [2.35, 47.0],
    [4.933, 86.0],
    [2.9, 63.0],
    [4.583, 85.0],
    [3.833, 82.0],
    [2.083, 57.0],
    [4.367, 82.0],
    [2.133, 67.0],
    [4.35, 74.0],
    [2.2, 54.0],
    [4.45, 83.0],
    [3.567, 73.0],
    [4.5, 73.0],
    [4.15, 88.0],
    [3.817, 80.0],
    [3.917, 71.0],
    [4.45, 83.0],
    [2.0, 56.0],
    [4.283, 79.0],
    [4.767, 78.0],
    [4.533, 84.0],
    [1.85, 58.0],
    [4.25, 83.0],
    [1.983, 43.0],
    [2.25, 60.0],
    [4.75, 75.0],
    [4.117, 81.0],
    [2.15, 46.0],
    [4.417, 90.0],
    [1.817, 46.0],
    [4.467, 74.0],
  ]
  let model : GaussianHMM = {
    n_components: 2,
    n_features: 2,
    covariance_type: Full,
    startprob: [0.5, 0.5],
    transmat: [[0.4, 0.6], [0.5, 0.5]],
    means: [[2.0, 54.0], [4.3, 80.0]],
    covars: FullCov([[[0.15, 0.8], [0.8, 35.0]], [[0.20, 0.9], [0.9, 36.0]]]),
    min_covar: 1.0e-3,
    means_prior: 0.0,
    means_weight: 0.0,
    covars_prior: 0.0,
    covars_weight: 0.0,
  }
  (model, obs)
}

///|
/// Load one of the seven built-in benchmarks as a complete `HmmWorkload`:
/// `"casino"`, `"weather"`, `"market_regimes"`, `"sensor_counts"`, `"bimodal_gmm"`,
/// `"usgs_earthquakes"` (USGS 1900–2006 M>=7.0 counts), or `"old_faithful"`
/// (Yellowstone Old Faithful 272-event bivariate eruption-duration/waiting series).
pub fn load_benchmark(name : String) -> Result[HmmWorkload, HmmError] {
  match name {
    "casino" => {
      let (m, obs, _) = benchmark_casino()
      Ok({
        title: "Occasionally Dishonest Casino (CategoricalHMM)",
        model: Categorical(m),
        observations: CategoricalObs(obs),
        lengths: None,
        algorithm: Viterbi,
        state_labels: ["Fair", "Loaded"],
        fit_options: FitOptions::default(n_iter=50, tol=1.0e-5, params="ste"),
      })
    }
    "weather" => {
      let (m, obs, _) = benchmark_weather()
      Ok({
        title: "Weather-Activity Chain (CategoricalHMM)",
        model: Categorical(m),
        observations: CategoricalObs(obs),
        lengths: None,
        algorithm: Viterbi,
        state_labels: ["Sunny", "Cloudy", "Rainy"],
        fit_options: FitOptions::default(n_iter=50, tol=1.0e-5, params="ste"),
      })
    }
    "market_regimes" => {
      let (m, obs, _) = benchmark_market_regimes()
      Ok({
        title: "Multi-Regime Market Switching (GaussianHMM Full)",
        model: Gaussian(m),
        observations: ContinuousObs(obs),
        lengths: None,
        algorithm: Viterbi,
        state_labels: ["Bull", "Neutral", "Crisis"],
        fit_options: FitOptions::default(n_iter=60, tol=1.0e-5, params="stmc"),
      })
    }
    "sensor_counts" => {
      let (m, obs, _) = benchmark_sensor_counts()
      Ok({
        title: "Server Request & Error Count Bursts (PoissonHMM)",
        model: Poisson(m),
        observations: CountObs(obs),
        lengths: None,
        algorithm: Viterbi,
        state_labels: ["Idle", "Nominal", "Spike"],
        fit_options: FitOptions::default(n_iter=60, tol=1.0e-5, params="stl"),
      })
    }
    "bimodal_gmm" => {
      let (m, obs, _) = benchmark_bimodal_gmm()
      Ok({
        title: "Bimodal Telemetry Switching (GMMHMM Full)",
        model: Gmm(m),
        observations: ContinuousObs(obs),
        lengths: None,
        algorithm: Viterbi,
        state_labels: ["Regime A", "Regime B"],
        fit_options: FitOptions::default(n_iter=40, tol=1.0e-5, params="stmcw"),
      })
    }
    "usgs_earthquakes" => {
      let (m, obs) = benchmark_usgs_earthquakes()
      Ok({
        title: "USGS Worldwide Major Earthquakes 1900-2006 (PoissonHMM)",
        model: Poisson(m),
        observations: CountObs(obs),
        lengths: None,
        algorithm: Viterbi,
        state_labels: ["Quiet", "Moderate", "Active"],
        fit_options: FitOptions::default(n_iter=80, tol=1.0e-6, params="stl"),
      })
    }
    "old_faithful" => {
      let (m, obs) = benchmark_old_faithful()
      Ok({
        title: "Yellowstone Old Faithful Geyser Eruptions (T=272, GaussianHMM Full)",
        model: Gaussian(m),
        observations: ContinuousObs(obs),
        lengths: None,
        algorithm: Viterbi,
        state_labels: ["Short", "Long"],
        fit_options: FitOptions::default(n_iter=80, tol=1.0e-6, params="stmc"),
      })
    }
    _ => Err(InvalidParameter("unknown benchmark name '" + name + "'"))
  }
}

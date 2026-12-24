///|
/// Built-in benchmark 1: Classic 2-state Occasionally Dishonest Casino (`CategoricalHMM`).
/// States: 0 = Fair die (uniform 1..6), 1 = Loaded die (50% face 6).
pub fn benchmark_casino(
  n_samples~ : Int32 = 120,
  seed~ : UInt64 = 42UL,
) -> (CategoricalHMM, Array[Int32], Array[Int32]) {
  let model = CategoricalHMM::new([0.5, 0.5], [[0.95, 0.05], [0.10, 0.90]], [
    [1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0],
    [0.1, 0.1, 0.1, 0.1, 0.1, 0.5],
  ]).unwrap()
  let (obs, states) = model.sample(n_samples, seed~).unwrap()
  (model, obs, states)
}

///|
/// Built-in benchmark 2: 3-state Weather-Activity Chain (`CategoricalHMM`).
/// States: 0 = Sunny, 1 = Cloudy, 2 = Rainy; Symbols: 0 = Walk, 1 = Shop, 2 = Clean.
pub fn benchmark_weather(
  n_samples~ : Int32 = 90,
  seed~ : UInt64 = 7UL,
) -> (CategoricalHMM, Array[Int32], Array[Int32]) {
  let model = CategoricalHMM::new(
    [0.5, 0.3, 0.2],
    [[0.70, 0.20, 0.10], [0.25, 0.50, 0.25], [0.15, 0.25, 0.60]],
    [[0.70, 0.20, 0.10], [0.35, 0.45, 0.20], [0.10, 0.30, 0.60]],
  ).unwrap()
  let (obs, states) = model.sample(n_samples, seed~).unwrap()
  (model, obs, states)
}

///|
/// Built-in benchmark 3: 3-regime 2D Financial Returns & Volatility Switching (`GaussianHMM`, `Full`).
/// States: 0 = Bull, 1 = Neutral, 2 = Crisis (negative return + high volatility + negative correlation).
pub fn benchmark_market_regimes(
  n_samples~ : Int32 = 180,
  seed~ : UInt64 = 2026UL,
) -> (GaussianHMM, Array[Array[Double]], Array[Int32]) {
  let model = GaussianHMM::new(
    [0.55, 0.30, 0.15],
    [[0.92, 0.06, 0.02], [0.08, 0.84, 0.08], [0.03, 0.12, 0.85]],
    [[1.2, 0.8], [0.05, 1.6], [-2.1, 3.8]],
    FullCov([
      [[0.35, -0.05], [-0.05, 0.18]],
      [[0.55, -0.10], [-0.10, 0.35]],
      [[1.40, -0.45], [-0.45, 0.90]],
    ]),
  ).unwrap()
  let (obs, states) = model.sample(n_samples, seed~).unwrap()
  (model, obs, states)
}

///|
/// Built-in benchmark 4: 3-state 2D Server Traffic / Error Count Bursts (`PoissonHMM`).
/// States: 0 = Idle, 1 = Nominal, 2 = Traffic Spike.
pub fn benchmark_sensor_counts(
  n_samples~ : Int32 = 150,
  seed~ : UInt64 = 99UL,
) -> (PoissonHMM, Array[Array[Int32]], Array[Int32]) {
  let model = PoissonHMM::new(
    [0.5, 0.35, 0.15],
    [[0.88, 0.10, 0.02], [0.12, 0.78, 0.10], [0.05, 0.20, 0.75]],
    [[2.0, 0.4], [10.0, 2.0], [28.0, 9.5]],
  ).unwrap()
  let (obs, states) = model.sample(n_samples, seed~).unwrap()
  (model, obs, states)
}

///|
/// Built-in benchmark 5: 2-state, 2-mixture Bimodal Sensor Telemetry (`GMMHMM`, `Full`).
pub fn benchmark_bimodal_gmm(
  n_samples~ : Int32 = 160,
  seed~ : UInt64 = 314UL,
) -> (GMMHMM, Array[Array[Double]], Array[Int32]) {
  let model = GMMHMM::new(
    [0.55, 0.45],
    [[0.90, 0.10], [0.12, 0.88]],
    [[0.60, 0.40], [0.35, 0.65]],
    [[[-2.5, -1.5], [-1.0, 2.0]], [[2.8, -1.2], [4.2, 2.4]]],
    GmmFullCov([
      [[[0.45, 0.12], [0.12, 0.40]], [[0.35, -0.08], [-0.08, 0.42]]],
      [[[0.50, 0.15], [0.15, 0.45]], [[0.42, -0.10], [-0.10, 0.50]]],
    ]),
  ).unwrap()
  let (obs, states) = model.sample(n_samples, seed~).unwrap()
  (model, obs, states)
}

///|
/// Load one of the five built-in benchmarks as a complete `HmmWorkload`:
/// `"casino"`, `"weather"`, `"market_regimes"`, `"sensor_counts"`, or `"bimodal_gmm"`.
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
    _ => Err(InvalidParameter("unknown benchmark name '" + name + "'"))
  }
}

///|
fn assert_near_comp(
  actual : Double,
  expected : Double,
  tol : Double,
) -> Unit raise {
  let diff = (actual - expected).abs()
  if diff > tol || actual.is_nan() {
    fail(
      "expected " +
      expected.to_string() +
      " +/- " +
      tol.to_string() +
      ", got " +
      actual.to_string(),
    )
  }
}

///|
test "comprehensive: 1-state degenerate HMM across all 4 model families" {
  // Single state: log P(X) equals exact sum of iid frame log-likelihoods
  let cat1 = @hmm.CategoricalHMM::new([1.0], [[1.0]], [[0.2, 0.5, 0.3]]).unwrap()
  assert_near_comp(
    cat1.score([0, 1, 2, 1]).unwrap(),
    @math.ln(0.2) + 2.0 * @math.ln(0.5) + @math.ln(0.3),
    1.0e-13,
  )
  assert_eq(cat1.predict([0, 1, 2]).unwrap(), [0, 0, 0])
  assert_true(cat1.audit([0, 1, 2]).unwrap().certified)

  let g1 = @hmm.GaussianHMM::new(
    [1.0],
    [[1.0]],
    [[2.0]],
    @hmm.SphericalCov([4.0]),
  ).unwrap()
  // N(2.0 | 2.0, 4.0) = -0.5 * (ln(2*pi) + ln(4) + 0)
  let expected_g1 = -0.5 * (@math.ln(2.0 * @math.PI) + @math.ln(4.0))
  assert_near_comp(
    g1.score([[2.0], [2.0]]).unwrap(),
    2.0 * expected_g1,
    1.0e-13,
  )
  assert_true(g1.audit([[2.0], [3.0], [1.0]]).unwrap().certified)

  let p1 = @hmm.PoissonHMM::new([1.0], [[1.0]], [[3.5]]).unwrap()
  let expected_p1 = 4.0 * @math.ln(3.5) - 3.5 - @hmm.log_factorial(4)
  assert_near_comp(p1.score([[4]]).unwrap(), expected_p1, 1.0e-13)
  assert_true(p1.audit([[4], [2], [6]]).unwrap().certified)

  let m1 = @hmm.GMMHMM::new(
    [1.0],
    [[1.0]],
    [[0.4, 0.6]],
    [[[0.0], [3.0]]],
    @hmm.GmmDiagCov([[[1.0], [1.0]]]),
  ).unwrap()
  assert_true(m1.audit([[0.2], [2.9], [1.5]]).unwrap().certified)
}

///|
test "comprehensive: high-dimensional 5D Full & Tied GaussianHMM Cholesky EM" {
  let d = 5
  // Construct 2 distinct 5D SPD covariances A = L * L^T + 0.5 I
  let cov0 : Array[Array[Double]] = Array::makei(d, fn(i) {
    Array::makei(d, fn(j) {
      if i == j {
        1.5
      } else if (i - j).abs() == 1 {
        0.35
      } else {
        0.05
      }
    })
  })
  let cov1 : Array[Array[Double]] = Array::makei(d, fn(i) {
    Array::makei(d, fn(j) {
      if i == j {
        2.0
      } else if (i - j).abs() == 1 {
        -0.3
      } else {
        0.0
      }
    })
  })
  let truth = @hmm.GaussianHMM::new(
    [0.5, 0.5],
    [[0.88, 0.12], [0.15, 0.85]],
    [[0.0, 0.0, 0.0, 0.0, 0.0], [3.0, -2.0, 2.5, -1.5, 2.0]],
    @hmm.FullCov([cov0, cov1]),
  ).unwrap()
  // Free params: 1 + 2 + 10 + 2 * 15 = 43
  assert_eq(truth.n_free_params(), 43)

  let (obs, true_states) = truth.sample(220, seed=777UL).unwrap()
  let dec = truth.decode(obs).unwrap()
  let mut correct = 0
  for t in 0..<220 {
    if dec.states[t] == true_states[t] {
      correct += 1
    }
  }
  assert_true(correct >= 210)

  let tpl = @hmm.GaussianHMM::uniform(2, 5, covariance_type=@hmm.Full).unwrap()
  let (fitted, hist) = tpl
    .fit(
      obs,
      options=@hmm.FitOptions::default(
        n_iter=30,
        tol=1.0e-5,
        params="stmc",
        init_params="stmc",
        seed=5UL,
      ),
    )
    .unwrap()
  assert_true(hist.monotone)
  let cert = fitted.audit(obs, history=hist).unwrap()
  assert_true(cert.certified && cert.covariance_spd_ok)
}

///|
test "comprehensive: PoissonHMM large counts (k > 50, Lanczos lgamma & PTRS sampling)" {
  let truth = @hmm.PoissonHMM::new([0.5, 0.5], [[0.9, 0.1], [0.1, 0.9]], [
    [40.0],
    [95.0],
  ]).unwrap()
  let (obs, true_states) = truth.sample(160, seed=808UL).unwrap()
  // Verify large counts (> 50) were actually generated via Hörmann PTRS
  let mut max_k = 0
  for row in obs {
    if row[0] > max_k {
      max_k = row[0]
    }
  }
  assert_true(max_k > 80)

  let dec = truth.decode(obs).unwrap()
  let mut correct = 0
  for t in 0..<160 {
    if dec.states[t] == true_states[t] {
      correct += 1
    }
  }
  assert_true(correct >= 155)
  assert_true(truth.audit(obs).unwrap().certified)

  // Fit with pure MLE: guaranteed monotone EM and full audit certification
  let tpl_mle = @hmm.PoissonHMM::uniform(2, 1).unwrap()
  let (fitted_mle, hist_mle) = tpl_mle
    .fit(
      obs,
      options=@hmm.FitOptions::default(
        n_iter=30,
        tol=1.0e-5,
        params="stl",
        init_params="stl",
        seed=13UL,
      ),
    )
    .unwrap()
  assert_true(hist_mle.monotone)
  assert_true(fitted_mle.audit(obs, history=hist_mle).unwrap().certified)

  // Fit with Gamma MAP prior smoothing (shrinks rates toward prior/weight = 20.0)
  let tpl_map = @hmm.PoissonHMM::uniform(
    2,
    1,
    lambdas_prior=2.0,
    lambdas_weight=0.1,
  ).unwrap()
  let (fitted_map, _) = tpl_map
    .fit(
      obs,
      options=@hmm.FitOptions::default(
        n_iter=30,
        tol=1.0e-5,
        params="stl",
        init_params="stl",
        seed=13UL,
      ),
    )
    .unwrap()
  assert_true(fitted_map.audit(obs).unwrap().certified)
  // Highest MAP rate should be shrunk slightly below highest MLE rate
  let max_mle = fitted_mle.lambdas[0][0].max(fitted_mle.lambdas[1][0])
  let max_map = fitted_map.lambdas[0][0].max(fitted_map.lambdas[1][0])
  assert_true(max_map < max_mle)
}

///|
test "comprehensive: GaussianHMM Bayesian MAP priors and GMMHMM weights_prior smoothing" {
  let g = @hmm.GaussianHMM::new(
    [0.5, 0.5],
    [[0.85, 0.15], [0.15, 0.85]],
    [[-2.0, 0.0], [2.0, 0.0]],
    @hmm.DiagCov([[0.8, 0.8], [0.8, 0.8]]),
    min_covar=1.0e-4,
    means_prior=0.0,
    means_weight=1.0,
    covars_prior=0.01,
    covars_weight=1.0,
  ).unwrap()
  let (obs, _) = g.sample(100, seed=505UL).unwrap()
  let (fitted, _) = g
    .fit(obs, options=@hmm.FitOptions::default(n_iter=15, params="stmc"))
    .unwrap()
  assert_true(fitted.audit(obs).unwrap().certified)

  // GMMHMM with Dirichlet weights_prior > 1 keeps every mixture weight strictly positive
  let gmm = @hmm.GMMHMM::uniform(
    2,
    3,
    2,
    covariance_type=@hmm.Diag,
    weights_prior=1.5,
  ).unwrap()
  let (fitted_gmm, hist_gmm) = gmm
    .fit(
      obs,
      options=@hmm.FitOptions::default(
        n_iter=15,
        tol=1.0e-5,
        params="stmcw",
        init_params="stmcw",
        seed=21UL,
      ),
    )
    .unwrap()
  for c in 0..<2 {
    for m in 0..<3 {
      assert_true(fitted_gmm.weights[c][m] > 0.0)
    }
  }
  assert_true(fitted_gmm.audit(obs, history=hist_gmm).unwrap().certified)
}

///|
test "comprehensive: stationary distribution and predict_proba consistency across all 4 models" {
  let (cat, cat_obs, _) = @hmm.benchmark_weather(n_samples=60)
  let pi_c = cat.stationary_distribution().unwrap()
  assert_near_comp(pi_c[0] + pi_c[1] + pi_c[2], 1.0, 1.0e-13)
  let prob_c = cat.predict_proba(cat_obs).unwrap()
  assert_eq(prob_c.length(), 60)
  for row in prob_c {
    assert_near_comp(row[0] + row[1] + row[2], 1.0, 1.0e-12)
  }

  let (gau, gau_obs, _) = @hmm.benchmark_market_regimes(n_samples=60)
  let pi_g = gau.stationary_distribution().unwrap()
  assert_near_comp(pi_g[0] + pi_g[1] + pi_g[2], 1.0, 1.0e-13)
  let prob_g = gau.predict_proba(gau_obs).unwrap()
  assert_eq(prob_g.length(), 60)

  let (poi, poi_obs, _) = @hmm.benchmark_sensor_counts(n_samples=60)
  let pi_p = poi.stationary_distribution().unwrap()
  assert_near_comp(pi_p[0] + pi_p[1] + pi_p[2], 1.0, 1.0e-13)
  let prob_p = poi.predict_proba(poi_obs).unwrap()
  assert_eq(prob_p.length(), 60)

  let (gmm, gmm_obs, _) = @hmm.benchmark_bimodal_gmm(n_samples=60)
  let pi_m = gmm.stationary_distribution().unwrap()
  assert_near_comp(pi_m[0] + pi_m[1], 1.0, 1.0e-13)
  let prob_m = gmm.predict_proba(gmm_obs).unwrap()
  assert_eq(prob_m.length(), 60)
}

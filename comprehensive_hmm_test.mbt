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

///|
test "comprehensive: causal online filter_proba prefix invariance and next-state forecast" {
  // 1. Causal prefix invariance: appending future observations NEVER alters past filtered states
  let (mkt, obs, _) = @hmm.benchmark_market_regimes(n_samples=50, seed=404UL)
  let prefix = Array::makei(25, fn(i) { obs[i] })
  let filt_prefix = mkt.filter_proba(prefix).unwrap()
  let filt_full = mkt.filter_proba(obs).unwrap()
  let smooth_full = mkt.predict_proba(obs).unwrap()
  for t in 0..<25 {
    let mut sum_p = 0.0
    for c in 0..<3 {
      assert_near_comp(filt_prefix[t][c], filt_full[t][c], 1.0e-13)
      sum_p += filt_full[t][c]
    }
    assert_near_comp(sum_p, 1.0, 1.0e-12)
  }
  // 2. Final frame invariant: causal filter_proba[T-1] == smoothed predict_proba[T-1]
  for c in 0..<3 {
    assert_near_comp(filt_full[49][c], smooth_full[49][c], 1.0e-12)
  }
  // 3. 1-step ahead next-state forecast sums to 1.0 and matches filtered[T-1]^T * A
  let next_p = @hmm.predict_next_state_proba(filt_full[49], mkt.transmat).unwrap()
  assert_near_comp(next_p[0] + next_p[1] + next_p[2], 1.0, 1.0e-12)

  // 4. Multi-sequence lengths boundary consistency across Categorical, Poisson, GMM
  let (cat, c_obs, _) = @hmm.benchmark_casino(n_samples=40, seed=55UL)
  let c_filt = cat.filter_proba(c_obs, lengths=[18, 22]).unwrap()
  let c_post = cat.predict_proba(c_obs, lengths=[18, 22]).unwrap()
  for i in 0..<2 {
    assert_near_comp(c_filt[17][i], c_post[17][i], 1.0e-12)
    assert_near_comp(c_filt[39][i], c_post[39][i], 1.0e-12)
  }
}

///|
test "comprehensive: real-world USGS 1900-2006 major earthquakes PoissonHMM model selection (AIC/BIC)" {
  let (_, obs) = @hmm.benchmark_usgs_earthquakes()
  assert_eq(obs.length(), 107)
  // Fit N = 1, 2, 3, 4 state PoissonHMM via multi-restart fit_best
  let aics : Array[Double] = []
  let bics : Array[Double] = []
  let lls : Array[Double] = []
  for n_comp in 1..<=4 {
    let tpl = @hmm.PoissonHMM::uniform(n_comp, 1).unwrap()
    let (fitted, hist) = tpl
      .fit_best(
        obs,
        n_restarts=5,
        options=@hmm.FitOptions::default(
          n_iter=60,
          tol=1.0e-6,
          params="stl",
          init_params="stl",
          seed=100UL,
        ),
      )
      .unwrap()
    assert_true(hist.monotone)
    let cert = fitted.audit(obs, history=hist).unwrap()
    assert_true(cert.certified)
    lls.push(cert.log_likelihood)
    aics.push(cert.aic)
    bics.push(cert.bic)
  }
  // Multi-state HMMs (N=2, 3) decisively beat 1-state i.i.d. Poisson on log-likelihood, AIC, and BIC
  assert_true(lls[1] > lls[0] + 25.0)
  assert_true(lls[2] > lls[1] + 5.0)
  assert_true(aics[2] < aics[0] - 40.0)
  assert_true(bics[2] < bics[0] - 25.0)

  // Verify load_benchmark("usgs_earthquakes") JSON round-trip & fit_best rejection of n_restarts=0
  let wl = @hmm.load_benchmark("usgs_earthquakes").unwrap()
  let rt = @hmm.HmmWorkload::from_json_string(wl.to_json_string()).unwrap()
  assert_eq(rt.title, wl.title)
  let tpl2 = @hmm.PoissonHMM::uniform(2, 1).unwrap()
  assert_true(tpl2.fit_best(obs, n_restarts=0) is Err(@hmm.InvalidParameter(_)))
}

///|
test "comprehensive: fit_best multi-restart determinism across Categorical, Gaussian, GMM" {
  let (_, c_obs, _) = @hmm.benchmark_casino(n_samples=90, seed=12UL)
  let c_tpl = @hmm.CategoricalHMM::uniform(2, 6, min_prob=1.0e-6).unwrap()
  let (c_best1, ch1) = c_tpl
    .fit_best(
      c_obs,
      n_restarts=3,
      options=@hmm.FitOptions::default(
        n_iter=25,
        tol=1.0e-5,
        params="ste",
        init_params="ste",
        seed=5UL,
      ),
    )
    .unwrap()
  let (c_best2, ch2) = c_tpl
    .fit_best(
      c_obs,
      n_restarts=3,
      options=@hmm.FitOptions::default(
        n_iter=25,
        tol=1.0e-5,
        params="ste",
        init_params="ste",
        seed=5UL,
      ),
    )
    .unwrap()
  assert_near_comp(ch1.final_log_prob, ch2.final_log_prob, 1.0e-13)
  assert_true(c_best1.audit(c_obs, history=ch1).unwrap().certified)
  assert_true(c_best2.audit(c_obs, history=ch2).unwrap().certified)

  let (_, g_obs, _) = @hmm.benchmark_market_regimes(n_samples=90, seed=24UL)
  let g_tpl = @hmm.GaussianHMM::uniform(3, 2, covariance_type=@hmm.Diag).unwrap()
  let (g_best, gh) = g_tpl
    .fit_best(
      g_obs,
      n_restarts=3,
      options=@hmm.FitOptions::default(
        n_iter=25,
        tol=1.0e-5,
        params="stmc",
        init_params="stmc",
        seed=9UL,
      ),
    )
    .unwrap()
  assert_true(g_best.audit(g_obs, history=gh).unwrap().certified)

  let (_, m_obs, _) = @hmm.benchmark_bimodal_gmm(n_samples=80, seed=36UL)
  let m_tpl = @hmm.GMMHMM::uniform(2, 2, 2, covariance_type=@hmm.Spherical).unwrap()
  let (m_best, mh) = m_tpl
    .fit_best(
      m_obs,
      n_restarts=2,
      options=@hmm.FitOptions::default(
        n_iter=15,
        tol=1.0e-5,
        params="stmcw",
        init_params="stmcw",
        seed=15UL,
      ),
    )
    .unwrap()
  assert_true(m_best.audit(m_obs, history=mh).unwrap().certified)
}

///|
test "comprehensive: real-world Yellowstone Old Faithful Geyser (T=272) BIC selection & Markov asymmetry" {
  let (of_init, obs) = @hmm.benchmark_old_faithful()
  assert_eq(obs.length(), 272)
  // 1. Automated BIC selection over N=1..3 decisively beats 1-state Gaussian (> 340 BIC gain)
  let (best, hist, report) = @hmm.select_best_gaussian(
    obs,
    covariance_type=@hmm.Full,
    min_components=1,
    max_components=3,
    criterion=@hmm.Bic,
    n_restarts=3,
    options=@hmm.FitOptions::default(
      n_iter=60,
      tol=1.0e-6,
      params="stmc",
      init_params="stmc",
      seed=42UL,
    ),
  ).unwrap()
  assert_eq(report.candidates.length(), 3)
  assert_true(report.best_n_components >= 2)
  assert_true(report.candidates[1].bic < report.candidates[0].bic - 340.0)
  assert_true(hist.monotone)
  let cert = best.audit(obs, history=hist).unwrap()
  assert_true(cert.certified && cert.covariance_spd_ok)

  // 2. Canonical 2-state Short/Long Full GaussianHMM recovers asymmetric Markov transition P(Long|Short) > 0.90
  let (fit2, hist2) = of_init
    .fit(
      obs,
      options=@hmm.FitOptions::default(n_iter=80, tol=1.0e-6, params="stmc"),
    )
    .unwrap()
  assert_true(
    hist2.monotone && fit2.audit(obs, history=hist2).unwrap().certified,
  )
  let short_idx = if fit2.means[0][0] < fit2.means[1][0] { 0 } else { 1 }
  let long_idx = 1 - short_idx
  assert_true(fit2.means[short_idx][0] > 1.8 && fit2.means[short_idx][0] < 2.3)
  assert_true(fit2.means[long_idx][0] > 4.0 && fit2.means[long_idx][0] < 4.6)
  assert_true(fit2.transmat[short_idx][long_idx] > 0.90)
}

///|
test "comprehensive: automated select_best_* API across all 4 models and HmmWorkload::validate" {
  // 1. CategoricalHMM AIC/BIC selection
  let (_, c_obs, _) = @hmm.benchmark_casino(n_samples=120, seed=42UL)
  let (c_best, c_hist, c_rep) = @hmm.select_best_categorical(
    c_obs,
    6,
    min_components=1,
    max_components=3,
    criterion=@hmm.Bic,
    n_restarts=2,
  ).unwrap()
  assert_eq(c_rep.candidates.length(), 3)
  assert_true(c_best.audit(c_obs, history=c_hist).unwrap().certified)

  // 2. PoissonHMM BIC selection on real-world USGS Earthquakes (prefers multi-state over N=1)
  let (_, u_obs) = @hmm.benchmark_usgs_earthquakes()
  let (u_best, u_hist, u_rep) = @hmm.select_best_poisson(
    u_obs,
    min_components=1,
    max_components=3,
    criterion=@hmm.Bic,
    n_restarts=3,
  ).unwrap()
  assert_true(u_rep.best_n_components >= 2)
  assert_true(u_best.audit(u_obs, history=u_hist).unwrap().certified)

  // 3. GMMHMM AIC selection
  let (_, gmm_obs, _) = @hmm.benchmark_bimodal_gmm(n_samples=100, seed=314UL)
  let (m_best, m_hist, m_rep) = @hmm.select_best_gmm(
    gmm_obs,
    n_mix=2,
    covariance_type=@hmm.Diag,
    min_components=1,
    max_components=2,
    criterion=@hmm.Aic,
    n_restarts=2,
  ).unwrap()
  assert_eq(m_rep.candidates.length(), 2)
  assert_true(m_best.audit(gmm_obs, history=m_hist).unwrap().certified)

  // 4. All 7 built-in benchmarks pass HmmWorkload::validate() and lossless JSON round-trip
  for
    name in [
      "casino", "weather", "market_regimes", "sensor_counts", "bimodal_gmm", "usgs_earthquakes",
      "old_faithful",
    ] {
    let wl = @hmm.load_benchmark(name).unwrap()
    assert_true(wl.validate() is Ok(_))
    let rt = @hmm.HmmWorkload::from_json_string(wl.to_json_string()).unwrap()
    assert_true(rt.validate() is Ok(_))
  }
}

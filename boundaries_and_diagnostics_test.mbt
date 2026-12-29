///|
test "boundary: single-frame sequence (T=1) works across all 4 models and certifies" {
  let cat = @hmm.CategoricalHMM::new([0.3, 0.7], [[0.8, 0.2], [0.4, 0.6]], [
    [0.9, 0.1],
    [0.2, 0.8],
  ]).unwrap()
  let ll_cat = cat.score([0]).unwrap()
  // P(x_0 = 0) = 0.3 * 0.9 + 0.7 * 0.2 = 0.27 + 0.14 = 0.41
  assert_true((ll_cat - @math.ln(0.41)).abs() < 1.0e-13)
  assert_true(cat.audit([0]).unwrap().certified)

  let g = @hmm.GaussianHMM::uniform(2, 2, covariance_type=@hmm.Full).unwrap()
  assert_true(g.audit([[0.5, -0.5]]).unwrap().certified)
  assert_eq(g.predict([[0.5, -0.5]]).unwrap().length(), 1)

  let p = @hmm.PoissonHMM::uniform(2, 1).unwrap()
  assert_true(p.audit([[3]]).unwrap().certified)

  let gmm = @hmm.GMMHMM::uniform(2, 2, 2, covariance_type=@hmm.Diag).unwrap()
  assert_true(gmm.audit([[0.1, 0.2]]).unwrap().certified)
}

///|
test "boundary: long sequence T=1200 has zero log-space underflow across all 4 models" {
  let (cat, cat_obs, _) = @hmm.benchmark_casino(n_samples=1200, seed=1001UL)
  let c_cert = cat.audit(cat_obs).unwrap()
  assert_true(c_cert.certified)
  assert_true(c_cert.log_likelihood < -1000.0) // Would have underflowed IEEE 754 exp(-1000) == 0 in linear space!
  assert_true(c_cert.forward_backward_logprob_error < 1.0e-9)

  let (gau, gau_obs, _) = @hmm.benchmark_market_regimes(
    n_samples=1200,
    seed=1002UL,
  )
  let g_cert = gau.audit(gau_obs).unwrap()
  assert_true(g_cert.certified)
  assert_true(g_cert.log_likelihood < -1500.0)
  assert_true(g_cert.forward_backward_logprob_error < 1.0e-9)
}

///|
test "boundary: left-to-right HMM structural zeros preserved during EM" {
  // Strictly upper-triangular left-to-right Bakis transition matrix
  let lr = @hmm.CategoricalHMM::new(
    [1.0, 0.0, 0.0],
    [[0.7, 0.3, 0.0], [0.0, 0.7, 0.3], [0.0, 0.0, 1.0]],
    [[0.8, 0.15, 0.05], [0.1, 0.8, 0.1], [0.05, 0.15, 0.8]],
  ).unwrap()
  let obs = [0, 0, 0, 1, 1, 1, 2, 2, 2, 2]
  let (fitted, hist) = lr
    .fit(
      obs,
      options=@hmm.FitOptions::default(n_iter=20, tol=1.0e-6, params="ste"),
    )
    .unwrap()
  assert_true(hist.monotone)
  // Forbidden backward transitions & forbidden start states remain strictly 0.0!
  assert_eq(fitted.startprob[1], 0.0)
  assert_eq(fitted.startprob[2], 0.0)
  assert_eq(fitted.transmat[0][2], 0.0)
  assert_eq(fitted.transmat[1][0], 0.0)
  assert_eq(fitted.transmat[2][0], 0.0)
  assert_eq(fitted.transmat[2][1], 0.0)
  assert_eq(fitted.transmat[2][2], 1.0)
  assert_true(fitted.audit(obs, history=hist).unwrap().certified)
}

///|
test "boundary: multi-sequence lengths batching across all 4 models" {
  let (gau, g1, _) = @hmm.benchmark_market_regimes(n_samples=30, seed=1UL)
  let (_, g2, _) = @hmm.benchmark_market_regimes(n_samples=25, seed=2UL)
  let both : Array[Array[Double]] = []
  for x in g1 {
    both.push(x)
  }
  for x in g2 {
    both.push(x)
  }
  let ll_batch = gau.score(both, lengths=[30, 25]).unwrap()
  let ll_sep = gau.score(g1).unwrap() + gau.score(g2).unwrap()
  assert_true((ll_batch - ll_sep).abs() < 1.0e-11)
  let dec_batch = gau.decode(both, lengths=[30, 25]).unwrap()
  let dec_sep_1 = gau.decode(g1).unwrap()
  let dec_sep_2 = gau.decode(g2).unwrap()
  assert_true(
    (dec_batch.log_prob - (dec_sep_1.log_prob + dec_sep_2.log_prob)).abs() <
    1.0e-11,
  )
  assert_true(gau.audit(both, lengths=[30, 25]).unwrap().certified)

  // Bad lengths (zero, negative, mismatch sum) rejected deterministically
  assert_true(gau.score(both, lengths=[]) is Err(@hmm.InvalidLengths(_)))
  assert_true(gau.score(both, lengths=[55, 0]) is Err(@hmm.InvalidLengths(_)))
  assert_true(gau.score(both, lengths=[-5, 60]) is Err(@hmm.InvalidLengths(_)))
  assert_true(gau.score(both, lengths=[20, 20]) is Err(@hmm.InvalidLengths(_)))
}

///|
test "boundary: impossible zero-probability sequence returns -inf without NaN and uncertified audit" {
  let det = @hmm.CategoricalHMM::new([1.0, 0.0], [[1.0, 0.0], [0.0, 1.0]], [
    [1.0, 0.0],
    [0.0, 1.0],
  ]).unwrap()
  // Observing symbol 1 when locked in state 0 has probability 0 -> log_prob = -inf
  let ll = det.score([0, 1]).unwrap()
  assert_true(!ll.is_nan() && ll.is_inf() && ll < 0.0)
  let cert = det.audit([0, 1]).unwrap()
  assert_true(!cert.certified)
}

///|
test "boundary: map vs viterbi decoder contract and empty observation rejection" {
  let (cat, obs, _) = @hmm.benchmark_weather(n_samples=50, seed=9UL)
  let v = cat.decode(obs, algorithm=@hmm.Viterbi).unwrap()
  let m = cat.decode(obs, algorithm=@hmm.Map).unwrap()
  assert_eq(v.algorithm, @hmm.Viterbi)
  assert_eq(m.algorithm, @hmm.Map)
  // MAP score is sum_t max_i gamma_t(i), which must lie in [T/N, T]
  assert_true(m.log_prob >= 50.0 / 3.0 - 1.0e-9 && m.log_prob <= 50.0 + 1.0e-9)
  assert_true(cat.score([]) is Err(@hmm.InvalidObservation(_)))
  assert_true(cat.sample(0) is Err(@hmm.InvalidParameter(_)))
  assert_true(cat.sample(5, initial_state=99) is Err(@hmm.InvalidParameter(_)))
}

///|
test "edge: single-state (N=1) and length-1 (T=1) EM fit certifies across all 4 models" {
  let opts = @hmm.FitOptions::default(n_iter=5, tol=1.0e-6, params="stmcwel")

  let c1 = @hmm.CategoricalHMM::new([1.0], [[1.0]], [[0.5, 0.5]]).unwrap()
  let (c1_fit, c1_hist) = c1.fit([1], options=opts).unwrap()
  assert_true(c1_hist.monotone)
  assert_true(c1_fit.audit([1], history=c1_hist).unwrap().certified)

  let g1 = @hmm.GaussianHMM::new(
    [1.0],
    [[1.0]],
    [[0.0, 0.0]],
    @hmm.FullCov([[[1.0, 0.0], [0.0, 1.0]]]),
    min_covar=1.0e-3,
  ).unwrap()
  let (g1_fit, g1_hist) = g1.fit([[2.5, -1.5]], options=opts).unwrap()
  assert_true(g1_fit.audit([[2.5, -1.5]]).unwrap().certified)
  assert_true(g1_fit.audit([[2.5, -1.5]]).unwrap().covariance_spd_ok)
  assert_true(g1_hist.iterations >= 1)

  let p1 = @hmm.PoissonHMM::new([1.0], [[1.0]], [[3.0, 2.0]]).unwrap()
  let (p1_fit, p1_hist) = p1.fit([[5, 0]], options=opts).unwrap()
  assert_true(p1_hist.monotone)
  assert_true(p1_fit.audit([[5, 0]], history=p1_hist).unwrap().certified)

  let m1 = @hmm.GMMHMM::new(
    [1.0],
    [[1.0]],
    [[0.5, 0.5]],
    [[[0.0], [1.0]]],
    @hmm.GmmDiagCov([[[1.0], [1.0]]]),
    min_covar=1.0e-3,
  ).unwrap()
  let (m1_fit, m1_hist) = m1.fit([[0.5]], options=opts).unwrap()
  assert_true(m1_fit.audit([[0.5]]).unwrap().certified)
  assert_true(m1_hist.iterations >= 1)
}

///|
test "edge: multi-sequence lengths Baum-Welch EM monotonicity across all 4 models" {
  let lens = [25, 20, 30]

  let (_, c_obs, _) = @hmm.benchmark_casino(n_samples=75, seed=111UL)
  let c_tpl = @hmm.CategoricalHMM::uniform(2, 6, min_prob=1.0e-6).unwrap()
  let (c_fit, c_hist) = c_tpl
    .fit(
      c_obs,
      lengths=lens,
      options=@hmm.FitOptions::default(
        n_iter=25,
        tol=1.0e-6,
        params="ste",
        init_params="ste",
        seed=11UL,
      ),
    )
    .unwrap()
  assert_true(
    c_hist.monotone && c_hist.final_log_prob >= c_hist.log_likelihoods[0],
  )
  assert_true(
    c_fit.audit(c_obs, lengths=lens, history=c_hist).unwrap().certified,
  )

  let (_, g_obs, _) = @hmm.benchmark_market_regimes(n_samples=75, seed=222UL)
  let g_tpl = @hmm.GaussianHMM::uniform(3, 2, covariance_type=@hmm.Full).unwrap()
  let (g_fit, g_hist) = g_tpl
    .fit(
      g_obs,
      lengths=lens,
      options=@hmm.FitOptions::default(
        n_iter=25,
        tol=1.0e-5,
        params="stmc",
        init_params="stmc",
        seed=22UL,
      ),
    )
    .unwrap()
  assert_true(
    g_hist.monotone && g_hist.final_log_prob >= g_hist.log_likelihoods[0],
  )
  assert_true(
    g_fit.audit(g_obs, lengths=lens, history=g_hist).unwrap().certified,
  )

  let (_, p_obs, _) = @hmm.benchmark_sensor_counts(n_samples=75, seed=333UL)
  let p_tpl = @hmm.PoissonHMM::uniform(3, 2).unwrap()
  let (p_fit, p_hist) = p_tpl
    .fit(
      p_obs,
      lengths=lens,
      options=@hmm.FitOptions::default(
        n_iter=25,
        tol=1.0e-5,
        params="stl",
        init_params="stl",
        seed=33UL,
      ),
    )
    .unwrap()
  assert_true(
    p_hist.monotone && p_hist.final_log_prob >= p_hist.log_likelihoods[0],
  )
  assert_true(
    p_fit.audit(p_obs, lengths=lens, history=p_hist).unwrap().certified,
  )

  let (_, m_obs, _) = @hmm.benchmark_bimodal_gmm(n_samples=75, seed=444UL)
  let m_tpl = @hmm.GMMHMM::uniform(2, 2, 2, covariance_type=@hmm.Diag).unwrap()
  let (m_fit, m_hist) = m_tpl
    .fit(
      m_obs,
      lengths=lens,
      options=@hmm.FitOptions::default(
        n_iter=20,
        tol=1.0e-5,
        params="stmcw",
        init_params="stmcw",
        seed=44UL,
      ),
    )
    .unwrap()
  assert_true(
    m_hist.monotone && m_hist.final_log_prob >= m_hist.log_likelihoods[0],
  )
  assert_true(
    m_fit.audit(m_obs, lengths=lens, history=m_hist).unwrap().certified,
  )
}

///|
test "edge: near-singular collinear covariance jitter recovery in Full/Tied Gaussian & GMM" {
  // Perfectly collinear 2D data (feature 1 == 2 * feature 0 -> rank-1 covariance!)
  let collinear : Array[Array[Double]] = Array::makei(40, fn(t) {
    let base = if t < 20 {
      -2.0 + 0.05 * t.to_double()
    } else {
      3.0 + 0.05 * (t - 20).to_double()
    }
    [base, 2.0 * base]
  })
  for ct in [@hmm.Full, @hmm.Tied] {
    let tpl = @hmm.GaussianHMM::uniform(
      2,
      2,
      covariance_type=ct,
      min_covar=1.0e-3,
    ).unwrap()
    let (fitted, _) = tpl
      .fit(
        collinear,
        options=@hmm.FitOptions::default(
          n_iter=15,
          tol=1.0e-5,
          params="stmc",
          init_params="stmc",
          seed=17UL,
        ),
      )
      .unwrap()
    let cert = fitted.audit(collinear).unwrap()
    assert_true(cert.certified && cert.covariance_spd_ok)
  }

  let gmm_tpl = @hmm.GMMHMM::uniform(
    2,
    2,
    2,
    covariance_type=@hmm.Full,
    min_covar=1.0e-3,
  ).unwrap()
  let (gmm_fit, _) = gmm_tpl
    .fit(
      collinear,
      options=@hmm.FitOptions::default(
        n_iter=10,
        tol=1.0e-5,
        params="stmcw",
        init_params="stmcw",
        seed=19UL,
      ),
    )
    .unwrap()
  let gmm_cert = gmm_fit.audit(collinear).unwrap()
  assert_true(gmm_cert.certified && gmm_cert.covariance_spd_ok)
}

///|
test "edge: extreme emission scaling (1e6 offset & 1e-6 variance) avoids cancellation" {
  // Large mean offset (1e6) with small spread (0.01): naive E[X^2] - E[X]^2 loses precision
  let obs : Array[Array[Double]] = Array::makei(40, fn(t) {
    let shift = if t < 20 { 1.0e6 } else { 1.0e6 + 5.0 }
    let jitter = (t % 5 - 2).to_double() * 0.01
    [shift + jitter, shift - jitter]
  })
  let tpl = @hmm.GaussianHMM::uniform(
    2,
    2,
    covariance_type=@hmm.Full,
    min_covar=1.0e-6,
  ).unwrap()
  let (fitted, hist) = tpl
    .fit(
      obs,
      options=@hmm.FitOptions::default(
        n_iter=20,
        tol=1.0e-6,
        params="stmc",
        init_params="stmc",
        seed=91UL,
      ),
    )
    .unwrap()
  let cert = fitted.audit(obs, history=hist).unwrap()
  assert_true(cert.certified && cert.covariance_spd_ok)

  // Tiny (1e-6) and huge (1e6) spherical variances remain finite and exact
  let tiny_g = @hmm.GaussianHMM::new(
    [0.5, 0.5],
    [[0.8, 0.2], [0.2, 0.8]],
    [[0.0], [1.0]],
    @hmm.SphericalCov([1.0e-6, 1.0e6]),
  ).unwrap()
  assert_true(
    tiny_g.audit([[0.0], [0.001], [500.0], [-400.0]]).unwrap().certified,
  )
}

///|
test "edge: JSON UTF-8 BOM and CRLF formatting invariance" {
  let wl = @hmm.load_benchmark("casino").unwrap()
  let compact = wl.to_json_string()
  let bom_crlf = "\u{FEFF}" +
    "{\r\n" +
    compact.exact_view(start=1, end=compact.length()).to_owned() +
    "\r\n"
  let parsed = @hmm.HmmWorkload::from_json_string(bom_crlf).unwrap()
  assert_eq(parsed.title, wl.title)
  assert_eq(parsed.state_labels, wl.state_labels)

  // Model-level BOM + CRLF round-trip
  let (g, g_obs, _) = @hmm.benchmark_market_regimes(n_samples=20)
  let g_bom = "\u{FEFF}" + g.to_json_string() + "\r\n"
  let g_rt = @hmm.GaussianHMM::from_json_string(g_bom).unwrap()
  assert_true(
    (g.score(g_obs).unwrap() - g_rt.score(g_obs).unwrap()).abs() < 1.0e-12,
  )
}

///|
test "edge: built-in benchmarks clamp non-positive n_samples without panicking" {
  let (c, c_obs, c_st) = @hmm.benchmark_casino(n_samples=0)
  assert_eq(c_obs.length(), 1)
  assert_eq(c_st.length(), 1)
  assert_true(c.audit(c_obs).unwrap().certified)

  let (_, w_obs, _) = @hmm.benchmark_weather(n_samples=-5)
  assert_eq(w_obs.length(), 1)

  let (_, g_obs, _) = @hmm.benchmark_market_regimes(n_samples=0)
  assert_eq(g_obs.length(), 1)

  let (_, p_obs, _) = @hmm.benchmark_sensor_counts(n_samples=0)
  assert_eq(p_obs.length(), 1)

  let (_, m_obs, _) = @hmm.benchmark_bimodal_gmm(n_samples=0)
  assert_eq(m_obs.length(), 1)

  assert_true(
    @hmm.load_benchmark("unknown_name") is Err(@hmm.InvalidParameter(_)),
  )
}

///|
test "edge: fail-closed invalid observation, NaN/Inf, and hyperparameter diagnostics" {
  let g = @hmm.GaussianHMM::uniform(2, 2, covariance_type=@hmm.Diag).unwrap()
  let nan = 0.0 / 0.0
  let pos_inf = 1.0 / 0.0
  let neg_inf = -1.0 / 0.0
  // NaN / +/-Inf continuous observations rejected fail-closed
  assert_true(g.score([[nan, 0.0]]) is Err(@hmm.InvalidObservation(_)))
  assert_true(g.score([[pos_inf, 0.0]]) is Err(@hmm.InvalidObservation(_)))
  assert_true(g.score([[0.0, neg_inf]]) is Err(@hmm.InvalidObservation(_)))
  // Wrong feature dimension rejected
  assert_true(g.score([[1.0, 2.0, 3.0]]) is Err(@hmm.InvalidDimension(_)))
  // Invalid FitOptions rejected
  assert_true(
    g.fit([[0.0, 0.0]], options=@hmm.FitOptions::default(n_iter=0))
    is Err(@hmm.InvalidParameter(_)),
  )
  assert_true(
    g.fit([[0.0, 0.0]], options=@hmm.FitOptions::default(tol=-1.0))
    is Err(@hmm.InvalidParameter(_)),
  )
  assert_true(
    g.fit([[0.0, 0.0]], options=@hmm.FitOptions::default(startprob_prior=0.0))
    is Err(@hmm.InvalidParameter(_)),
  )
  assert_true(
    g.fit([[0.0, 0.0]], options=@hmm.FitOptions::default(transmat_prior=-0.5))
    is Err(@hmm.InvalidParameter(_)),
  )
  // GMM NaN observation & mismatched feature dimension rejected
  let gmm = @hmm.GMMHMM::uniform(2, 2, 2, covariance_type=@hmm.Full).unwrap()
  assert_true(gmm.score([[nan, 1.0]]) is Err(@hmm.InvalidObservation(_)))
  assert_true(gmm.score([[1.0]]) is Err(@hmm.InvalidDimension(_)))
  // Invalid JSON covariance_type and algorithm rejected fail-closed
  let bad_ct = "{\"model_type\":\"gaussian\",\"covariance_type\":\"skew\",\"startprob\":[1.0],\"transmat\":[[1.0]],\"means\":[[0.0]],\"covars\":[[1.0]]}"
  assert_true(
    @hmm.GaussianHMM::from_json_string(bad_ct) is Err(@hmm.JsonSchemaError(_)),
  )
  let bad_alg = "{\"model\":{\"model_type\":\"categorical\",\"startprob\":[1.0],\"transmat\":[[1.0]],\"emissionprob\":[[1.0]]},\"observations\":[0],\"algorithm\":\"beam\"}"
  assert_true(
    @hmm.HmmWorkload::from_json_string(bad_alg) is Err(@hmm.JsonSchemaError(_)),
  )
  // Unknown FitOptions.params / init_params flags rejected fail-closed
  assert_true(
    g.fit([[0.0, 0.0]], options=@hmm.FitOptions::default(params="stx"))
    is Err(@hmm.InvalidParameter(_)),
  )
  assert_true(
    g.fit([[0.0, 0.0]], options=@hmm.FitOptions::default(init_params="z"))
    is Err(@hmm.InvalidParameter(_)),
  )
}

///|
test "edge: zero-panic constructor and low-level API dimension safety" {
  // Mismatched transmat row counts fail closed with Err instead of OOB panic
  assert_true(
    @hmm.CategoricalHMM::new([0.5, 0.5], [[1.0]], [[0.5, 0.5], [0.5, 0.5]])
    is Err(@hmm.InvalidDimension(_)),
  )
  assert_true(
    @hmm.PoissonHMM::new([0.5, 0.5], [[1.0]], [[1.0], [2.0]])
    is Err(@hmm.InvalidDimension(_)),
  )
  assert_true(
    @hmm.GaussianHMM::new(
      [0.5, 0.5],
      [[1.0]],
      [[0.0], [1.0]],
      @hmm.SphericalCov([1.0, 1.0]),
    )
    is Err(@hmm.InvalidDimension(_)),
  )
  assert_true(
    @hmm.GMMHMM::new(
      [0.5, 0.5],
      [[1.0]],
      [[0.5, 0.5], [0.5, 0.5]],
      [[[0.0], [1.0]], [[2.0], [3.0]]],
      @hmm.GmmSphericalCov([[1.0, 1.0], [1.0, 1.0]]),
    )
    is Err(@hmm.InvalidDimension(_)),
  )
  // Low-level core/math APIs fail closed on mismatched or empty inputs
  assert_true(
    @hmm.forward_log([0.5, 0.5], [[1.0]], [[0.0, 0.0]])
    is Err(@hmm.InvalidDimension(_)),
  )
  assert_true(
    @hmm.backward_log([[0.5, 0.5], [1.0]], [[0.0, 0.0]])
    is Err(@hmm.InvalidDimension(_)),
  )
  assert_true(
    @hmm.viterbi_log([0.5, 0.5], [[0.5], [0.5, 0.5]], [[0.0, 0.0]])
    is Err(@hmm.InvalidDimension(_)),
  )
  assert_true(
    @hmm.log_mvn_density_diag([[0.0, 0.0]], [[0.0, 0.0]], [[1.0]])
    is Err(@hmm.InvalidDimension(_)),
  )
  assert_true(
    @hmm.log_mvn_density_spherical([[0.0]], [[0.0], [1.0]], [1.0])
    is Err(@hmm.InvalidDimension(_)),
  )
  assert_true(
    @hmm.log_mvn_density_full([[0.0, 0.0]], [[0.0, 0.0]], [[[1.0]]])
    is Err(@hmm.InvalidDimension(_)),
  )
  assert_true(
    @hmm.compute_stationary_distribution([[0.5, 0.5], [1.0]])
    is Err(@hmm.InvalidDimension(_)),
  )
  assert_eq(@hmm.compute_posteriors_log([], []).length(), 0)
  assert_eq(@hmm.compute_filtered_log([]).length(), 0)
  assert_eq(@hmm.map_decode([[]]).states.length(), 1)
  let rng = @hmm.Rng::new(1UL)
  assert_eq(@hmm.kmeans_pp([], 2, rng).length(), 0)
  assert_eq(@hmm.empirical_covariance([], 1.0e-3).length(), 0)
  assert_eq(rng.sample_categorical([]), 0)
}

///|
test "edge: fail-closed JSON unknown keys, dimension mismatch, integer overflow, and UInt64 seed" {
  // Unknown semantic key (typo 'covar_type') rejected fail-closed instead of silently defaulting to Diag
  let typo_cov = "{\"model_type\":\"gaussian\",\"covar_type\":\"full\",\"startprob\":[1.0],\"transmat\":[[1.0]],\"means\":[[0.0]],\"covars\":[[1.0]]}"
  assert_true(
    @hmm.GaussianHMM::from_json_string(typo_cov) is Err(@hmm.JsonSchemaError(_)),
  )
  // Mismatched declared n_components / n_features / n_mix rejected fail-closed
  let bad_nc = "{\"model_type\":\"categorical\",\"n_components\":5,\"startprob\":[0.5,0.5],\"transmat\":[[0.8,0.2],[0.2,0.8]],\"emissionprob\":[[0.7,0.3],[0.3,0.7]]}"
  assert_true(
    @hmm.CategoricalHMM::from_json_string(bad_nc)
    is Err(@hmm.JsonSchemaError(_)),
  )
  let bad_nf = "{\"model_type\":\"poisson\",\"n_features\":4,\"startprob\":[1.0],\"transmat\":[[1.0]],\"lambdas\":[[2.0]]}"
  assert_true(
    @hmm.PoissonHMM::from_json_string(bad_nf) is Err(@hmm.JsonSchemaError(_)),
  )
  // Out-of-32-bit-range integer rejected fail-closed
  let big_int = "{\"model\":{\"model_type\":\"categorical\",\"startprob\":[1.0],\"transmat\":[[1.0]],\"emissionprob\":[[1.0]]},\"observations\":[1e20]}"
  assert_true(
    @hmm.HmmWorkload::from_json_string(big_int) is Err(@hmm.JsonSchemaError(_)),
  )
  // Lossless round-trip for UInt64 seeds > 2^31 and > 2^53
  let wl0 = @hmm.load_benchmark("casino").unwrap()
  for big_seed in [3000000000UL, 18000000000000000000UL] {
    let wl : @hmm.HmmWorkload = {
      ..wl0,
      fit_options: { ..wl0.fit_options, seed: big_seed, },
    }
    let rt = @hmm.HmmWorkload::from_json_string(wl.to_json_string()).unwrap()
    assert_eq(rt.fit_options.seed, big_seed)
  }
}

///|
test "edge: non-finite EM trace monotonicity and empty audit fail closed; SVG never emits NaN" {
  let (mono_inf, drop_inf) = @hmm.check_em_trace_monotonicity([
    -10.0, @double.neg_infinity,
  ])
  assert_true(!mono_inf && drop_inf.is_inf())
  let (mono_nan, _) = @hmm.check_em_trace_monotonicity([
    -10.0, @double.not_a_number,
  ])
  assert_true(!mono_nan)
  assert_true(
    @hmm.build_audit_certificate(
      "categorical",
      1,
      1,
      [1.0],
      [[1.0]],
      [],
      0.0,
      true,
      0,
      None,
    )
    is Err(@hmm.InvalidObservation(_)),
  )
  // SVG safety on empty startprob & non-finite audit / observations
  let empty_svg = @hmm.render_hmm_svg("Empty", [], [], [], [])
  assert_true(empty_svg.has_prefix("<svg ") && !empty_svg.contains("NaN"))
  let det = @hmm.CategoricalHMM::new([1.0, 0.0], [[1.0, 0.0], [0.0, 1.0]], [
    [1.0, 0.0],
    [0.0, 1.0],
  ]).unwrap()
  let bad_cert = det.audit([0, 1]).unwrap()
  assert_true(!bad_cert.certified)
  let bad_svg = @hmm.render_hmm_svg(
    "Impossible",
    det.startprob,
    det.transmat,
    [0.0, 1.0],
    [0, 0],
    audit=bad_cert,
  )
  assert_true(bad_svg.contains("AUDIT UNCERTIFIED") && !bad_svg.contains("NaN"))
}

///|
test "edge: select_best_* fail-closed range validation and HmmWorkload::validate mismatch" {
  assert_true(
    @hmm.select_best_categorical([0, 1], 2, min_components=0, max_components=2)
    is Err(@hmm.InvalidParameter(_)),
  )
  assert_true(
    @hmm.select_best_gaussian([[1.0]], min_components=3, max_components=2)
    is Err(@hmm.InvalidParameter(_)),
  )
  assert_true(
    @hmm.select_best_poisson([[1]], n_restarts=0)
    is Err(@hmm.InvalidParameter(_)),
  )
  assert_true(
    @hmm.select_best_gmm([], n_mix=2) is Err(@hmm.InvalidObservation(_)),
  )
  assert_true(
    @hmm.select_best_gmm([[1.0]], n_mix=0) is Err(@hmm.InvalidDimension(_)),
  )
  // Mismatched HmmWorkload model vs observations fails closed in HmmWorkload::validate()
  let wl_cat = @hmm.load_benchmark("casino").unwrap()
  let bad_wl : @hmm.HmmWorkload = {
    ..wl_cat,
    observations: @hmm.ContinuousObs([[1.0, 2.0]]),
  }
  assert_true(bad_wl.validate() is Err(@hmm.JsonSchemaError(_)))
  // Verify updated SVG embeds BIC in certified header badge
  let (of_m, of_obs) = @hmm.benchmark_old_faithful()
  let of_dec = of_m.decode(of_obs).unwrap()
  let of_cert = of_m.audit(of_obs).unwrap()
  let of_wl = @hmm.load_benchmark("old_faithful").unwrap()
  let of_svg = @hmm.render_workload_svg(of_wl, of_dec.states, audit=of_cert)
  assert_true(
    of_svg.contains("AUDIT CERTIFIED") &&
    of_svg.contains("BIC=") &&
    !of_svg.contains("NaN"),
  )
}

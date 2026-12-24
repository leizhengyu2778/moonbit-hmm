///|
fn assert_close_gg(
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
test "gaussian hmm all 4 covariance types: full, tied, diag, spherical fit & audit" {
  let truth_full = @hmm.GaussianHMM::new(
    [0.5, 0.3, 0.2],
    [[0.85, 0.10, 0.05], [0.10, 0.80, 0.10], [0.05, 0.15, 0.80]],
    [[3.0, 1.0], [-2.5, -1.5], [0.0, 4.5]],
    @hmm.FullCov([
      [[0.6, 0.25], [0.25, 0.5]],
      [[0.7, -0.3], [-0.3, 0.6]],
      [[0.4, 0.1], [0.1, 0.8]],
    ]),
  ).unwrap()
  assert_eq(truth_full.n_free_params(), 2 + 6 + 6 + 9)

  let (obs, true_states) = truth_full.sample(240, seed=555UL).unwrap()
  let vit = truth_full.decode(obs).unwrap()
  let mut acc = 0
  for t in 0..<240 {
    if vit.states[t] == true_states[t] {
      acc += 1
    }
  }
  assert_true(acc >= 225)

  // Fit all 4 covariance models from scratch on the same 2D multi-regime series
  let cov_types : Array[@hmm.CovarianceType] = [
    @hmm.Spherical,
    @hmm.Diag,
    @hmm.Full,
    @hmm.Tied,
  ]
  for ct in cov_types {
    let tpl = @hmm.GaussianHMM::uniform(
      3,
      2,
      covariance_type=ct,
      min_covar=1.0e-3,
    ).unwrap()
    let opts = @hmm.FitOptions::default(
      n_iter=60,
      tol=1.0e-5,
      params="stmc",
      init_params="stmc",
      seed=88UL,
    )
    let (fitted, hist) = tpl.fit(obs, options=opts).unwrap()
    assert_eq(fitted.covariance_type, ct)
    assert_true(hist.monotone)
    assert_true(hist.final_log_prob >= hist.log_likelihoods[0])
    let cert = fitted.audit(obs, history=hist).unwrap()
    assert_true(cert.certified)
    assert_true(cert.covariance_spd_ok)
    assert_true(cert.forward_backward_logprob_error < 1.0e-10)
    assert_true(cert.max_xi_marginal_error < 1.0e-11)
  }
}

///|
test "gaussian hmm spherical/diag/full equivalence when covariances match" {
  let start = [0.4, 0.6]
  let trans = [[0.8, 0.2], [0.3, 0.7]]
  let means = [[1.0, -1.0], [-2.0, 2.0]]
  let g_sph = @hmm.GaussianHMM::new(
    start,
    trans,
    means,
    @hmm.SphericalCov([0.5, 1.5]),
  ).unwrap()
  let g_diag = @hmm.GaussianHMM::new(
    start,
    trans,
    means,
    @hmm.DiagCov([[0.5, 0.5], [1.5, 1.5]]),
  ).unwrap()
  let g_full = @hmm.GaussianHMM::new(
    start,
    trans,
    means,
    @hmm.FullCov([[[0.5, 0.0], [0.0, 0.5]], [[1.5, 0.0], [0.0, 1.5]]]),
  ).unwrap()
  let (obs, _) = g_sph.sample(50, seed=19UL).unwrap()
  let ll_s = g_sph.score(obs).unwrap()
  let ll_d = g_diag.score(obs).unwrap()
  let ll_f = g_full.score(obs).unwrap()
  assert_close_gg(ll_s, ll_d, 1.0e-12)
  assert_close_gg(ll_s, ll_f, 1.0e-12)
  assert_eq(g_sph.predict(obs).unwrap(), g_full.predict(obs).unwrap())

  // Tied equivalence with identical full matrices
  let g_tied = @hmm.GaussianHMM::new(
    start,
    trans,
    means,
    @hmm.TiedCov([[0.8, 0.2], [0.2, 0.9]]),
  ).unwrap()
  let g_full_same = @hmm.GaussianHMM::new(
    start,
    trans,
    means,
    @hmm.FullCov([[[0.8, 0.2], [0.2, 0.9]], [[0.8, 0.2], [0.2, 0.9]]]),
  ).unwrap()
  assert_close_gg(
    g_tied.score(obs).unwrap(),
    g_full_same.score(obs).unwrap(),
    1.0e-12,
  )
}

///|
test "gaussian hmm selective freezing and invalid covariance rejection" {
  let model = @hmm.GaussianHMM::new(
    [0.5, 0.5],
    [[0.9, 0.1], [0.1, 0.9]],
    [[0.0, 0.0], [4.0, 4.0]],
    @hmm.DiagCov([[1.0, 1.0], [1.0, 1.0]]),
  ).unwrap()
  let (obs, _) = model.sample(80, seed=7UL).unwrap()
  // Freeze means & covars ("st" only)
  let opts = @hmm.FitOptions::default(n_iter=10, params="st", init_params="")
  let (fit_st, hist) = model.fit(obs, options=opts).unwrap()
  assert_true(hist.monotone)
  assert_eq(fit_st.means, model.means)
  assert_eq(fit_st.covars, model.covars)

  // Non-SPD full covariance rejected
  assert_true(
    @hmm.GaussianHMM::new(
      [0.5, 0.5],
      [[0.5, 0.5], [0.5, 0.5]],
      [[0.0, 0.0], [1.0, 1.0]],
      @hmm.FullCov([[[1.0, 2.0], [2.0, 1.0]], [[1.0, 0.0], [0.0, 1.0]]]),
    )
    is Err(@hmm.InvalidCovariance(_)),
  )
  // Negative diag variance rejected
  assert_true(
    @hmm.GaussianHMM::new(
      [0.5, 0.5],
      [[0.5, 0.5], [0.5, 0.5]],
      [[0.0, 0.0], [1.0, 1.0]],
      @hmm.DiagCov([[-0.1, 1.0], [1.0, 1.0]]),
    )
    is Err(@hmm.InvalidCovariance(_)),
  )
}

///|
test "gmm hmm bimodal multi-mixture inference, diag & full em recovery, and audit" {
  let truth = @hmm.GMMHMM::new(
    [0.5, 0.5],
    [[0.90, 0.10], [0.12, 0.88]],
    [[0.55, 0.45], [0.40, 0.60]],
    [[[-3.0, -2.0], [-1.0, 2.5]], [[3.0, -1.5], [4.5, 2.0]]],
    @hmm.GmmFullCov([
      [[[0.4, 0.1], [0.1, 0.4]], [[0.35, -0.05], [-0.05, 0.45]]],
      [[[0.5, 0.15], [0.15, 0.4]], [[0.4, -0.1], [-0.1, 0.5]]],
    ]),
  ).unwrap()
  // Free params: (2-1) + 2*1 + 2*(2-1) + 2*2*2 + 2*2*3 = 1 + 2 + 2 + 8 + 12 = 25
  assert_eq(truth.n_free_params(), 25)

  let (obs, true_states) = truth.sample(240, seed=314UL).unwrap()
  let vit = truth.decode(obs).unwrap()
  let mut correct = 0
  for t in 0..<240 {
    if vit.states[t] == true_states[t] {
      correct += 1
    }
  }
  assert_true(correct >= 220)

  // Fit Diag, Full, Spherical, and Tied GMMHMMs from scratch
  let cov_types : Array[@hmm.CovarianceType] = [
    @hmm.Diag,
    @hmm.Full,
    @hmm.Spherical,
    @hmm.Tied,
  ]
  for ct in cov_types {
    let tpl = @hmm.GMMHMM::uniform(
      2,
      2,
      2,
      covariance_type=ct,
      min_covar=1.0e-3,
    ).unwrap()
    let opts = @hmm.FitOptions::default(
      n_iter=40,
      tol=1.0e-5,
      params="stmcw",
      init_params="stmcw",
      seed=123UL,
    )
    let (fitted, hist) = tpl.fit(obs, options=opts).unwrap()
    assert_true(hist.monotone)
    assert_true(hist.final_log_prob >= hist.log_likelihoods[0])
    let cert = fitted.audit(obs, history=hist).unwrap()
    assert_true(cert.certified)
    assert_true(cert.covariance_spd_ok)
    assert_true(cert.max_emission_norm_error < 1.0e-12)
    assert_true(cert.forward_backward_logprob_error < 1.0e-10)
  }
}

///|
test "gmm hmm with n_mix=1 matches GaussianHMM identically" {
  let g = @hmm.GaussianHMM::new(
    [0.3, 0.7],
    [[0.75, 0.25], [0.15, 0.85]],
    [[1.0, 2.0], [-1.5, 0.5]],
    @hmm.FullCov([[[0.9, 0.3], [0.3, 0.7]], [[0.6, -0.2], [-0.2, 0.8]]]),
  ).unwrap()
  let gmm = @hmm.GMMHMM::new(
    [0.3, 0.7],
    [[0.75, 0.25], [0.15, 0.85]],
    [[1.0], [1.0]],
    [[[1.0, 2.0]], [[-1.5, 0.5]]],
    @hmm.GmmFullCov([[[[0.9, 0.3], [0.3, 0.7]]], [[[0.6, -0.2], [-0.2, 0.8]]]]),
  ).unwrap()
  let (obs, _) = g.sample(60, seed=404UL).unwrap()
  assert_close_gg(g.score(obs).unwrap(), gmm.score(obs).unwrap(), 1.0e-12)
  assert_eq(g.predict(obs).unwrap(), gmm.predict(obs).unwrap())
  // Single EM step from same initial params must produce identical updated log-likelihood
  let o1 = @hmm.FitOptions::default(n_iter=1, params="stmc", init_params="")
  let o2 = @hmm.FitOptions::default(n_iter=1, params="stmcw", init_params="")
  let (g1, h1) = g.fit(obs, options=o1).unwrap()
  let (m1, h2) = gmm.fit(obs, options=o2).unwrap()
  assert_close_gg(h1.final_log_prob, h2.final_log_prob, 1.0e-11)
  assert_close_gg(g1.score(obs).unwrap(), m1.score(obs).unwrap(), 1.0e-11)
}

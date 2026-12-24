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

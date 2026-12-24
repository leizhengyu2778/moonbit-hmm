///|
fn assert_close_cp(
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
test "categorical hmm casino inference, viterbi vs map, aic/bic, and audit" {
  let casino = @hmm.CategoricalHMM::new(
    [0.5, 0.5],
    [[0.95, 0.05], [0.10, 0.90]],
    [
      [1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0],
      [0.1, 0.1, 0.1, 0.1, 0.1, 0.5],
    ],
  ).unwrap()
  assert_eq(casino.n_free_params(), 1 + 2 + 10)

  let (obs, true_states) = casino.sample(200, seed=101UL).unwrap()
  assert_eq(obs.length(), 200)
  assert_eq(true_states.length(), 200)

  let ss = casino.score_samples(obs).unwrap()
  let ll_only = casino.score(obs).unwrap()
  assert_close_cp(ss.log_prob, ll_only, 1.0e-12)

  let vit = casino.decode(obs, algorithm=@hmm.Viterbi).unwrap()
  let map = casino.decode(obs, algorithm=@hmm.Map).unwrap()
  assert_eq(vit.states.length(), 200)
  assert_eq(map.states.length(), 200)
  // Viterbi joint log_prob must be <= marginal log P(X)
  assert_true(vit.log_prob <= ss.log_prob + 1.0e-12)
  // Decoding accuracy on well-separated casino chain should exceed 75%
  let mut matches = 0
  for t in 0..<200 {
    if vit.states[t] == true_states[t] {
      matches += 1
    }
  }
  assert_true(matches >= 150)

  let aic = casino.aic(obs).unwrap()
  let bic = casino.bic(obs).unwrap()
  assert_true(bic > aic) // ln(200) > 2

  let cert = casino.audit(obs).unwrap()
  assert_true(cert.certified)
  assert_true(cert.forward_backward_logprob_error < 1.0e-11)
  assert_true(cert.max_posterior_sum_error < 1.0e-12)
  assert_true(cert.max_xi_marginal_error < 1.0e-12)
}

///|
test "categorical hmm baum-welch em recovery, multi-sequence lengths, and selective freezing" {
  let truth = @hmm.CategoricalHMM::new(
    [0.7, 0.3],
    [[0.85, 0.15], [0.20, 0.80]],
    [[0.75, 0.20, 0.05], [0.05, 0.25, 0.70]],
  ).unwrap()
  let (s1, _) = truth.sample(250, seed=11UL).unwrap()
  let (s2, _) = truth.sample(250, seed=22UL).unwrap()
  let combined : Array[Int32] = []
  for x in s1 {
    combined.push(x)
  }
  for x in s2 {
    combined.push(x)
  }
  let lengths = [250, 250]

  // Multi-sequence score equals sum of individual scores
  let ll_comb = truth.score(combined, lengths~).unwrap()
  let ll_sum = truth.score(s1).unwrap() + truth.score(s2).unwrap()
  assert_close_cp(ll_comb, ll_sum, 1.0e-11)

  // Fit from scratch with init_params="ste"
  let template = @hmm.CategoricalHMM::uniform(2, 3, min_prob=1.0e-6).unwrap()
  let opts = @hmm.FitOptions::default(
    n_iter=80,
    tol=1.0e-6,
    params="ste",
    init_params="ste",
    seed=77UL,
  )
  let (fitted, hist) = template.fit(combined, lengths~, options=opts).unwrap()
  assert_true(hist.monotone)
  assert_true(hist.final_log_prob >= hist.log_likelihoods[0])
  // Fitted model should achieve log-likelihood >= truth - tiny sample margin
  assert_true(hist.final_log_prob >= ll_comb - 5.0)
  let cert = fitted.audit(combined, lengths~, history=hist).unwrap()
  assert_true(cert.certified)

  // Selective parameter freezing: freeze emissionprob ("st" only)
  let frozen_opts = @hmm.FitOptions::default(
    n_iter=15,
    tol=1.0e-6,
    params="st",
    init_params="",
  )
  let (frozen_fit, frozen_hist) = truth
    .fit(combined, lengths~, options=frozen_opts)
    .unwrap()
  assert_true(frozen_hist.monotone)
  assert_eq(frozen_fit.emissionprob, truth.emissionprob)
}

///|
test "categorical hmm dirichlet smoothing and strict boundary diagnostics" {
  // Symbol 2 never appears in training data; Dirichlet prior = 1.5 prevents zero collapse
  let init = @hmm.CategoricalHMM::uniform(2, 3, emissionprob_prior=1.5).unwrap()
  let obs = [0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 1]
  let (fitted, _) = init
    .fit(obs, options=@hmm.FitOptions::default(n_iter=10, params="ste"))
    .unwrap()
  assert_true(fitted.emissionprob[0][2] > 0.0)
  assert_true(fitted.emissionprob[1][2] > 0.0)

  // Invalid inputs rejected cleanly
  assert_true(
    @hmm.CategoricalHMM::new([0.6, 0.6], [[0.5, 0.5], [0.5, 0.5]], [
      [0.5, 0.5],
      [0.5, 0.5],
    ])
    is Err(@hmm.InvalidProbability(_)),
  )
  assert_true(fitted.score([0, 5]) is Err(@hmm.InvalidObservation(_)))
  assert_true(fitted.score([0, -1]) is Err(@hmm.InvalidObservation(_)))
  assert_true(
    fitted.score([0, 1, 0], lengths=[2, 2]) is Err(@hmm.InvalidLengths(_)),
  )
}

///|
test "poisson hmm multivariate inference, em recovery, zero-rate edge case, and audit" {
  let truth = @hmm.PoissonHMM::new([0.6, 0.4], [[0.90, 0.10], [0.15, 0.85]], [
    [2.0, 1.5],
    [14.0, 9.0],
  ]).unwrap()
  assert_eq(truth.n_free_params(), 1 + 2 + 4)

  let (obs, true_states) = truth.sample(300, seed=2026UL).unwrap()
  let vit = truth.decode(obs).unwrap()
  let mut correct = 0
  for t in 0..<300 {
    if vit.states[t] == true_states[t] {
      correct += 1
    }
  }
  assert_true(correct >= 280)

  // Fit from uniform template with K-means++ lambda init
  let tpl = @hmm.PoissonHMM::uniform(2, 2).unwrap()
  let opts = @hmm.FitOptions::default(
    n_iter=60,
    tol=1.0e-6,
    params="stl",
    init_params="stl",
    seed=33UL,
  )
  let (fitted, hist) = tpl.fit(obs, options=opts).unwrap()
  assert_true(hist.monotone)
  let cert = fitted.audit(obs, history=hist).unwrap()
  assert_true(cert.certified)
  assert_true(cert.forward_backward_logprob_error < 1.0e-10)
  // Recovered lambdas (up to state permutation) should match truth closely
  let (lo, hi) = if fitted.lambdas[0][0] < fitted.lambdas[1][0] {
    (0, 1)
  } else {
    (1, 0)
  }
  assert_close_cp(fitted.lambdas[lo][0], 2.0, 0.5)
  assert_close_cp(fitted.lambdas[hi][0], 14.0, 1.5)

  // Zero-rate edge case: lambda=0 emits k=0 with prob 1, k>0 with prob 0 (-inf)
  let zmodel = @hmm.PoissonHMM::new([0.5, 0.5], [[0.5, 0.5], [0.5, 0.5]], [
    [0.0],
    [5.0],
  ]).unwrap()
  let ll_mat = zmodel.compute_log_likelihood([[0], [3]]).unwrap()
  assert_close_cp(ll_mat[0][0], 0.0, 1.0e-14)
  assert_true(ll_mat[1][0] < -1.0e100)

  // Negative counts rejected
  assert_true(truth.score([[-1, 2]]) is Err(@hmm.InvalidObservation(_)))
}

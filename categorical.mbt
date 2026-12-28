///|
/// Hidden Markov Model with discrete categorical emissions, faithfully ported from
/// `hmmlearn.hmm.CategoricalHMM`.
#derive(Debug, Eq, ToJson)
pub(all) struct CategoricalHMM {
  n_components : Int32
  n_features : Int32
  startprob : Array[Double]
  transmat : Array[Array[Double]]
  emissionprob : Array[Array[Double]]
  /// Dirichlet prior concentration on each row of `emissionprob` (`1.0` = MLE).
  emissionprob_prior : Double
  /// Optional floor applied during M-step to prevent zero-probability collapse (`0.0` = off).
  min_prob : Double
}

///|
/// Construct and validate a `CategoricalHMM` with explicit parameters.
pub fn CategoricalHMM::new(
  startprob : Array[Double],
  transmat : Array[Array[Double]],
  emissionprob : Array[Array[Double]],
  emissionprob_prior~ : Double = 1.0,
  min_prob~ : Double = 0.0,
) -> Result[CategoricalHMM, HmmError] {
  let n_components = startprob.length()
  if n_components <= 0 {
    return Err(InvalidDimension("n_components must be positive"))
  }
  if transmat.length() != n_components {
    return Err(InvalidDimension("transmat row count must equal n_components"))
  }
  if emissionprob.length() != n_components {
    return Err(
      InvalidDimension("emissionprob row count must equal n_components"),
    )
  }
  let n_features = emissionprob[0].length()
  if n_features <= 0 {
    return Err(InvalidDimension("n_features must be positive"))
  }
  let model : CategoricalHMM = {
    n_components,
    n_features,
    startprob: startprob.copy(),
    transmat: Array::makei(n_components, fn(i) { transmat[i].copy() }),
    emissionprob: Array::makei(n_components, fn(i) { emissionprob[i].copy() }),
    emissionprob_prior,
    min_prob,
  }
  match model.validate() {
    Ok(_) => Ok(model)
    Err(e) => Err(e)
  }
}

///|
/// Construct a uniform valid `CategoricalHMM` (useful as a starting template before `fit`
/// with `init_params="ste"`).
pub fn CategoricalHMM::uniform(
  n_components : Int32,
  n_features : Int32,
  emissionprob_prior~ : Double = 1.0,
  min_prob~ : Double = 0.0,
) -> Result[CategoricalHMM, HmmError] {
  if n_components <= 0 || n_features <= 0 {
    return Err(
      InvalidDimension("n_components and n_features must both be positive"),
    )
  }
  let ps = 1.0 / n_components.to_double()
  let pe = 1.0 / n_features.to_double()
  let startprob = Array::make(n_components, ps)
  let transmat : Array[Array[Double]] = Array::makei(n_components, fn(_) {
    Array::make(n_components, ps)
  })
  let emissionprob : Array[Array[Double]] = Array::makei(n_components, fn(_) {
    Array::make(n_features, pe)
  })
  CategoricalHMM::new(
    startprob,
    transmat,
    emissionprob,
    emissionprob_prior~,
    min_prob~,
  )
}

///|
/// Strictly validate all `CategoricalHMM` dimensions, probability simplices, and priors.
pub fn CategoricalHMM::validate(
  self : CategoricalHMM,
) -> Result[Unit, HmmError] {
  if self.n_components <= 0 || self.n_features <= 0 {
    return Err(InvalidDimension("n_components and n_features must be positive"))
  }
  if !is_finite(self.emissionprob_prior) || self.emissionprob_prior <= 0.0 {
    return Err(InvalidParameter("emissionprob_prior must be finite and > 0"))
  }
  if !is_finite(self.min_prob) || self.min_prob < 0.0 {
    return Err(InvalidParameter("min_prob must be finite and >= 0"))
  }
  match validate_simplex(self.startprob, self.n_components, "startprob") {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  match
    validate_row_stochastic(
      self.transmat,
      self.n_components,
      self.n_components,
      "transmat",
    ) {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  match
    validate_row_stochastic(
      self.emissionprob,
      self.n_components,
      self.n_features,
      "emissionprob",
    ) {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  Ok(())
}

///|
/// Number of free scalar parameters matching `hmmlearn.hmm.CategoricalHMM`.
pub fn CategoricalHMM::n_free_params(self : CategoricalHMM) -> Int32 {
  let nc = self.n_components
  let nf = self.n_features
  nc - 1 + nc * (nc - 1) + nc * (nf - 1)
}

///|
/// Compute per-frame log emission likelihoods `log_frameprob[t][i] = ln P(obs[t] | z_t = i)`.
pub fn CategoricalHMM::compute_log_likelihood(
  self : CategoricalHMM,
  obs : Array[Int32],
) -> Result[Array[Array[Double]], HmmError] {
  if obs.is_empty() {
    return Err(InvalidObservation("observation sequence must be non-empty"))
  }
  let n_samples = obs.length()
  let nc = self.n_components
  let nf = self.n_features
  let out : Array[Array[Double]] = Array::makei(n_samples, fn(_) {
    Array::make(nc, @double.neg_infinity)
  })
  for t in 0..<n_samples {
    let sym = obs[t]
    if sym < 0 || sym >= nf {
      return Err(
        InvalidObservation(
          "categorical symbol at index " +
          t.to_string() +
          " out of range [0, " +
          nf.to_string() +
          "): got " +
          sym.to_string(),
        ),
      )
    }
    for i in 0..<nc {
      out[t][i] = safe_log(self.emissionprob[i][sym])
    }
  }
  Ok(out)
}

///|
fn slice_int_obs(
  obs : Array[Int32],
  start : Int32,
  end : Int32,
) -> Array[Int32] {
  Array::makei(end - start, fn(i) { obs[start + i] })
}

///|
/// Compute total log-likelihood `log P(obs | model)` across one or multiple sequences.
pub fn CategoricalHMM::score(
  self : CategoricalHMM,
  obs : Array[Int32],
  lengths? : Array[Int32],
) -> Result[Double, HmmError] {
  match self.validate() {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  let slices = match split_lengths(obs.length(), lengths) {
    Ok(s) => s
    Err(e) => return Err(e)
  }
  let mut total_ll = 0.0
  for sl in slices {
    let (s, e) = sl
    let sub = slice_int_obs(obs, s, e)
    let log_em = match self.compute_log_likelihood(sub) {
      Ok(v) => v
      Err(err) => return Err(err)
    }
    let fwd = match forward_log(self.startprob, self.transmat, log_em) {
      Ok(v) => v
      Err(err) => return Err(err)
    }
    total_ll += fwd.log_prob
  }
  Ok(total_ll)
}

///|
/// Compute total log-likelihood and per-frame state posterior probabilities `gamma[t][i]`.
pub fn CategoricalHMM::score_samples(
  self : CategoricalHMM,
  obs : Array[Int32],
  lengths? : Array[Int32],
) -> Result[ScoreSamplesResult, HmmError] {
  match self.validate() {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  let slices = match split_lengths(obs.length(), lengths) {
    Ok(s) => s
    Err(e) => return Err(e)
  }
  let mut total_ll = 0.0
  let posteriors : Array[Array[Double]] = []
  for sl in slices {
    let (s, e) = sl
    let sub = slice_int_obs(obs, s, e)
    let log_em = match self.compute_log_likelihood(sub) {
      Ok(v) => v
      Err(err) => return Err(err)
    }
    let fwd = match forward_log(self.startprob, self.transmat, log_em) {
      Ok(v) => v
      Err(err) => return Err(err)
    }
    let bwd = match backward_log(self.transmat, log_em) {
      Ok(v) => v
      Err(err) => return Err(err)
    }
    total_ll += fwd.log_prob
    let sub_post = compute_posteriors_log(fwd.fwd_lattice, bwd)
    for row in sub_post {
      posteriors.push(row)
    }
  }
  Ok({ log_prob: total_ll, posteriors, })
}

///|
/// Return per-frame state posterior probabilities `gamma[t][i] = P(z_t = i | obs)`.
pub fn CategoricalHMM::predict_proba(
  self : CategoricalHMM,
  obs : Array[Int32],
  lengths? : Array[Int32],
) -> Result[Array[Array[Double]], HmmError] {
  match self.score_samples(obs, lengths?) {
    Ok(r) => Ok(r.posteriors)
    Err(e) => Err(e)
  }
}

///|
/// Return causal online filtered state probabilities `P(z_t = i | x_0..x_t)` without
/// future lookahead (suitable for streaming/edge state estimation).
pub fn CategoricalHMM::filter_proba(
  self : CategoricalHMM,
  obs : Array[Int32],
  lengths? : Array[Int32],
) -> Result[Array[Array[Double]], HmmError] {
  match self.validate() {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  let slices = match split_lengths(obs.length(), lengths) {
    Ok(s) => s
    Err(e) => return Err(e)
  }
  let filtered : Array[Array[Double]] = []
  for sl in slices {
    let (s, e) = sl
    let sub = slice_int_obs(obs, s, e)
    let log_em = match self.compute_log_likelihood(sub) {
      Ok(v) => v
      Err(err) => return Err(err)
    }
    let fwd = match forward_log(self.startprob, self.transmat, log_em) {
      Ok(v) => v
      Err(err) => return Err(err)
    }
    for row in compute_filtered_log(fwd.fwd_lattice) {
      filtered.push(row)
    }
  }
  Ok(filtered)
}

///|
/// Decode the most probable hidden state sequence via Viterbi (default) or MAP.
pub fn CategoricalHMM::decode(
  self : CategoricalHMM,
  obs : Array[Int32],
  lengths? : Array[Int32],
  algorithm~ : DecodeAlgorithm = Viterbi,
) -> Result[DecodeResult, HmmError] {
  match self.validate() {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  let slices = match split_lengths(obs.length(), lengths) {
    Ok(s) => s
    Err(e) => return Err(e)
  }
  let mut total_score = 0.0
  let all_states : Array[Int32] = []
  for sl in slices {
    let (s, e) = sl
    let sub = slice_int_obs(obs, s, e)
    match algorithm {
      Viterbi => {
        let log_em = match self.compute_log_likelihood(sub) {
          Ok(v) => v
          Err(err) => return Err(err)
        }
        let dec = match viterbi_log(self.startprob, self.transmat, log_em) {
          Ok(v) => v
          Err(err) => return Err(err)
        }
        total_score += dec.log_prob
        for st in dec.states {
          all_states.push(st)
        }
      }
      Map => {
        let ss = match self.score_samples(sub) {
          Ok(v) => v
          Err(err) => return Err(err)
        }
        let dec = map_decode(ss.posteriors)
        total_score += dec.log_prob
        for st in dec.states {
          all_states.push(st)
        }
      }
    }
  }
  Ok({ log_prob: total_score, states: all_states, algorithm, })
}

///|
/// Return decoded hidden state indices (convenience wrapper over `decode`).
pub fn CategoricalHMM::predict(
  self : CategoricalHMM,
  obs : Array[Int32],
  lengths? : Array[Int32],
  algorithm~ : DecodeAlgorithm = Viterbi,
) -> Result[Array[Int32], HmmError] {
  match self.decode(obs, lengths?, algorithm~) {
    Ok(r) => Ok(r.states)
    Err(e) => Err(e)
  }
}

///|
/// Fit `CategoricalHMM` parameters by Baum-Welch EM on one or multiple sequences.
/// Supports Dirichlet smoothing (`emissionprob_prior`), `min_prob` floor, and
/// selective parameter freezing via `options.params` (`"s"`, `"t"`, `"e"`).
pub fn CategoricalHMM::fit(
  self : CategoricalHMM,
  obs : Array[Int32],
  lengths? : Array[Int32],
  options~ : FitOptions = FitOptions::default(params="ste"),
) -> Result[(CategoricalHMM, FitHistory), HmmError] {
  match self.validate() {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  match validate_fit_options(options) {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  let slices = match split_lengths(obs.length(), lengths) {
    Ok(s) => s
    Err(e) => return Err(e)
  }
  // Pre-validate all observation symbols
  for t in 0..<obs.length() {
    if obs[t] < 0 || obs[t] >= self.n_features {
      return Err(
        InvalidObservation(
          "categorical symbol at index " +
          t.to_string() +
          " out of range [0, " +
          self.n_features.to_string() +
          ")",
        ),
      )
    }
  }
  let nc = self.n_components
  let nf = self.n_features
  let rng = Rng::new(options.seed)
  let (init_s, init_t) = init_start_and_trans(
    self.startprob,
    self.transmat,
    options.init_params,
    rng,
  )
  let init_e : Array[Array[Double]] = if has_param(options.init_params, "e") {
    Array::makei(nc, fn(_) { random_simplex(nf, rng) })
  } else {
    Array::makei(nc, fn(i) { self.emissionprob[i].copy() })
  }
  let mut cur : CategoricalHMM = {
    ..self,
    startprob: init_s,
    transmat: init_t,
    emissionprob: init_e,
  }
  let lls : Array[Double] = []
  let mut converged = false
  let mut iters_done = 0
  for _ in 0..<options.n_iter {
    let start_stats = Array::make(nc, 0.0)
    let trans_stats : Array[Array[Double]] = Array::makei(nc, fn(_) {
      Array::make(nc, 0.0)
    })
    let obs_stats : Array[Array[Double]] = Array::makei(nc, fn(_) {
      Array::make(nf, 0.0)
    })
    let mut curr_ll = 0.0
    for sl in slices {
      let (s, e) = sl
      let sub = slice_int_obs(obs, s, e)
      let log_em = match cur.compute_log_likelihood(sub) {
        Ok(v) => v
        Err(err) => return Err(err)
      }
      let fwd = match forward_log(cur.startprob, cur.transmat, log_em) {
        Ok(v) => v
        Err(err) => return Err(err)
      }
      let bwd = match backward_log(cur.transmat, log_em) {
        Ok(v) => v
        Err(err) => return Err(err)
      }
      curr_ll += fwd.log_prob
      let post = compute_posteriors_log(fwd.fwd_lattice, bwd)
      for i in 0..<nc {
        start_stats[i] += post[0][i]
      }
      let (xi_sum, _) = compute_xi_sum_log(
        fwd.fwd_lattice,
        cur.transmat,
        bwd,
        log_em,
        post,
      )
      for i in 0..<nc {
        for j in 0..<nc {
          trans_stats[i][j] += xi_sum[i][j]
        }
      }
      for t in 0..<sub.length() {
        let sym = sub[t]
        for i in 0..<nc {
          obs_stats[i][sym] += post[t][i]
        }
      }
    }
    lls.push(curr_ll)
    iters_done += 1
    // M-step
    let (new_s, new_t) = mstep_start_and_trans(
      cur.startprob,
      cur.transmat,
      start_stats,
      trans_stats,
      options,
      min_prob=cur.min_prob,
    )
    let new_e : Array[Array[Double]] = Array::makei(nc, fn(i) {
      cur.emissionprob[i].copy()
    })
    if has_param(options.params, "e") {
      for i in 0..<nc {
        let row = Array::make(nf, 0.0)
        for k in 0..<nf {
          let raw = cur.emissionprob_prior - 1.0 + obs_stats[i][k]
          row[k] = raw.max(cur.min_prob)
        }
        if normalize_inplace(row) {
          new_e[i] = row
        }
      }
    }
    cur = { ..cur, startprob: new_s, transmat: new_t, emissionprob: new_e, }
    if lls.length() >= 2 {
      let delta = lls[lls.length() - 1] - lls[lls.length() - 2]
      if delta < options.tol {
        converged = true
        break
      }
    }
  }
  let final_ll = match cur.score(obs, lengths?) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let full_trace = lls.copy()
  full_trace.push(final_ll)
  let (monotone, max_drop) = check_em_trace_monotonicity(full_trace)
  let history : FitHistory = {
    log_likelihoods: lls,
    iterations: iters_done,
    converged,
    monotone,
    max_drop,
    final_log_prob: final_ll,
  }
  Ok((cur, history))
}

///|
/// Fit `CategoricalHMM` across `n_restarts` deterministic seeds (`options.seed + k`)
/// and return the candidate with the highest finite log-likelihood (escaping EM local optima).
pub fn CategoricalHMM::fit_best(
  self : CategoricalHMM,
  obs : Array[Int32],
  lengths? : Array[Int32],
  n_restarts~ : Int32 = 5,
  options~ : FitOptions = FitOptions::default(params="ste", init_params="ste"),
) -> Result[(CategoricalHMM, FitHistory), HmmError] {
  if n_restarts <= 0 {
    return Err(InvalidParameter("n_restarts must be positive"))
  }
  let mut best : (CategoricalHMM, FitHistory)? = None
  for k in 0..<n_restarts {
    let run_opts : FitOptions = {
      ..options,
      seed: options.seed + k.to_uint64(),
    }
    let cand = match self.fit(obs, lengths?, options=run_opts) {
      Ok(res) => res
      Err(e) => return Err(e)
    }
    best = match best {
      None => Some(cand)
      Some(prev) =>
        if is_finite(cand.1.final_log_prob) &&
          (
            !is_finite(prev.1.final_log_prob) ||
            cand.1.final_log_prob > prev.1.final_log_prob
          ) {
          Some(cand)
        } else {
          Some(prev)
        }
    }
  }
  match best {
    Some(res) => Ok(res)
    None => Err(InvalidParameter("n_restarts must be positive"))
  }
}

///|
/// Generate a synthetic observation and hidden-state sequence `(observations, states)`
/// deterministically from `seed`.
pub fn CategoricalHMM::sample(
  self : CategoricalHMM,
  n_samples : Int32,
  seed~ : UInt64 = 42UL,
  initial_state? : Int32,
) -> Result[(Array[Int32], Array[Int32]), HmmError] {
  match self.validate() {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  if n_samples <= 0 {
    return Err(InvalidParameter("n_samples must be positive"))
  }
  let rng = Rng::new(seed)
  let mut state = match initial_state {
    None => rng.sample_categorical(self.startprob)
    Some(s) => {
      if s < 0 || s >= self.n_components {
        return Err(
          InvalidParameter("initial_state out of range [0, n_components)"),
        )
      }
      s
    }
  }
  let obs = Array::make(n_samples, 0)
  let states = Array::make(n_samples, 0)
  for t in 0..<n_samples {
    if t > 0 {
      state = rng.sample_categorical(self.transmat[state])
    }
    states[t] = state
    obs[t] = rng.sample_categorical(self.emissionprob[state])
  }
  Ok((obs, states))
}

///|
/// Akaike Information Criterion: `-2 * score(obs) + 2 * n_free_params`.
pub fn CategoricalHMM::aic(
  self : CategoricalHMM,
  obs : Array[Int32],
  lengths? : Array[Int32],
) -> Result[Double, HmmError] {
  let ll = match self.score(obs, lengths?) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  Ok(-2.0 * ll + 2.0 * self.n_free_params().to_double())
}

///|
/// Bayesian Information Criterion: `-2 * score(obs) + n_free_params * ln(n_samples)`.
pub fn CategoricalHMM::bic(
  self : CategoricalHMM,
  obs : Array[Int32],
  lengths? : Array[Int32],
) -> Result[Double, HmmError] {
  let ll = match self.score(obs, lengths?) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  Ok(
    -2.0 * ll +
    self.n_free_params().to_double() * @math.ln(obs.length().to_double()),
  )
}

///|
/// Stationary state occupancy distribution `pi` satisfying `pi^T A = pi^T`.
pub fn CategoricalHMM::stationary_distribution(
  self : CategoricalHMM,
) -> Result[Array[Double], HmmError] {
  match self.validate() {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  compute_stationary_distribution(self.transmat)
}

///|
/// Compute an independent probability-conservation and EM-monotonicity audit certificate.
pub fn CategoricalHMM::audit(
  self : CategoricalHMM,
  obs : Array[Int32],
  lengths? : Array[Int32],
  history? : FitHistory,
) -> Result[HmmAuditCertificate, HmmError] {
  match self.validate() {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  let em_err = match
    validate_row_stochastic(
      self.emissionprob,
      self.n_components,
      self.n_features,
      "emissionprob",
      tol=1.0,
    ) {
    Ok(e) => e
    Err(e) => return Err(e)
  }
  let slices = match split_lengths(obs.length(), lengths) {
    Ok(s) => s
    Err(e) => return Err(e)
  }
  let seq_log_ems : Array[Array[Array[Double]]] = []
  for sl in slices {
    let (s, e) = sl
    let sub = slice_int_obs(obs, s, e)
    let log_em = match self.compute_log_likelihood(sub) {
      Ok(v) => v
      Err(err) => return Err(err)
    }
    seq_log_ems.push(log_em)
  }
  build_audit_certificate(
    "categorical",
    self.n_components,
    self.n_features,
    self.startprob,
    self.transmat,
    seq_log_ems,
    em_err,
    true,
    self.n_free_params(),
    history,
  )
}

///|
/// Hidden Markov Model with independent multivariate Poisson count emissions,
/// faithfully ported from `hmmlearn.hmm.PoissonHMM`.
#derive(Debug, Eq, ToJson)
pub(all) struct PoissonHMM {
  n_components : Int32
  n_features : Int32
  startprob : Array[Double]
  transmat : Array[Array[Double]]
  /// Poisson rate matrix `lambdas[c][f] >= 0` of shape `(n_components, n_features)`.
  lambdas : Array[Array[Double]]
  /// Gamma prior shape parameter `alpha` (`0.0` = unregularized MLE).
  lambdas_prior : Double
  /// Gamma prior rate parameter `beta` (`0.0` = unregularized MLE).
  lambdas_weight : Double
  /// Small positive floor applied to rates during M-step to avoid zero-rate collapse.
  min_lambda : Double
}

///|
/// Construct and validate a `PoissonHMM` with explicit parameters.
pub fn PoissonHMM::new(
  startprob : Array[Double],
  transmat : Array[Array[Double]],
  lambdas : Array[Array[Double]],
  lambdas_prior~ : Double = 0.0,
  lambdas_weight~ : Double = 0.0,
  min_lambda~ : Double = 1.0e-6,
) -> Result[PoissonHMM, HmmError] {
  let n_components = startprob.length()
  if n_components <= 0 {
    return Err(InvalidDimension("n_components must be positive"))
  }
  if transmat.length() != n_components {
    return Err(InvalidDimension("transmat row count must equal n_components"))
  }
  if lambdas.length() != n_components {
    return Err(InvalidDimension("lambdas row count must equal n_components"))
  }
  let n_features = lambdas[0].length()
  if n_features <= 0 {
    return Err(InvalidDimension("n_features must be positive"))
  }
  let model : PoissonHMM = {
    n_components,
    n_features,
    startprob: startprob.copy(),
    transmat: Array::makei(n_components, fn(i) { transmat[i].copy() }),
    lambdas: Array::makei(n_components, fn(i) { lambdas[i].copy() }),
    lambdas_prior,
    lambdas_weight,
    min_lambda,
  }
  match model.validate() {
    Ok(_) => Ok(model)
    Err(e) => Err(e)
  }
}

///|
/// Construct a uniform initial `PoissonHMM` template (intended for `fit` with `init_params="stl"`).
pub fn PoissonHMM::uniform(
  n_components : Int32,
  n_features : Int32,
  lambdas_prior~ : Double = 0.0,
  lambdas_weight~ : Double = 0.0,
  min_lambda~ : Double = 1.0e-6,
) -> Result[PoissonHMM, HmmError] {
  if n_components <= 0 || n_features <= 0 {
    return Err(InvalidDimension("n_components and n_features must be positive"))
  }
  let p = 1.0 / n_components.to_double()
  let startprob = Array::make(n_components, p)
  let transmat : Array[Array[Double]] = Array::makei(n_components, fn(_) {
    Array::make(n_components, p)
  })
  let lambdas : Array[Array[Double]] = Array::makei(n_components, fn(c) {
    Array::make(n_features, (c + 1).to_double())
  })
  PoissonHMM::new(
    startprob,
    transmat,
    lambdas,
    lambdas_prior~,
    lambdas_weight~,
    min_lambda~,
  )
}

///|
/// Strictly validate all `PoissonHMM` dimensions, probability simplices, and rates.
pub fn PoissonHMM::validate(self : PoissonHMM) -> Result[Unit, HmmError] {
  if self.n_components <= 0 || self.n_features <= 0 {
    return Err(InvalidDimension("n_components and n_features must be positive"))
  }
  if !is_finite(self.lambdas_prior) || self.lambdas_prior < 0.0 {
    return Err(InvalidParameter("lambdas_prior must be finite and >= 0"))
  }
  if !is_finite(self.lambdas_weight) || self.lambdas_weight < 0.0 {
    return Err(InvalidParameter("lambdas_weight must be finite and >= 0"))
  }
  if !is_finite(self.min_lambda) || self.min_lambda < 0.0 {
    return Err(InvalidParameter("min_lambda must be finite and >= 0"))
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
  if self.lambdas.length() != self.n_components {
    return Err(InvalidDimension("lambdas row count must equal n_components"))
  }
  for c in 0..<self.n_components {
    if self.lambdas[c].length() != self.n_features {
      return Err(InvalidDimension("lambdas row length must equal n_features"))
    }
    for f in 0..<self.n_features {
      let lam = self.lambdas[c][f]
      if !is_finite(lam) || lam < 0.0 {
        return Err(
          InvalidParameter(
            "Poisson lambda[" +
            c.to_string() +
            "][" +
            f.to_string() +
            "] must be finite and >= 0",
          ),
        )
      }
    }
  }
  Ok(())
}

///|
/// Number of free scalar parameters matching `hmmlearn.hmm.PoissonHMM`.
pub fn PoissonHMM::n_free_params(self : PoissonHMM) -> Int32 {
  let nc = self.n_components
  let nf = self.n_features
  nc - 1 + nc * (nc - 1) + nc * nf
}

///|
/// Compute exact Poisson log-PMF matrix `(T x N)` using exact `log_factorial(k)`.
pub fn PoissonHMM::compute_log_likelihood(
  self : PoissonHMM,
  obs : Array[Array[Int32]],
) -> Result[Array[Array[Double]], HmmError] {
  if obs.is_empty() {
    return Err(InvalidObservation("observation sequence must be non-empty"))
  }
  let n_samples = obs.length()
  let nc = self.n_components
  let nf = self.n_features
  let out : Array[Array[Double]] = Array::makei(n_samples, fn(_) {
    Array::make(nc, 0.0)
  })
  for t in 0..<n_samples {
    let row = obs[t]
    if row.length() != nf {
      return Err(
        InvalidDimension(
          "observation at index " +
          t.to_string() +
          " must have " +
          nf.to_string() +
          " features, got " +
          row.length().to_string(),
        ),
      )
    }
    for f in 0..<nf {
      if row[f] < 0 {
        return Err(
          InvalidObservation(
            "Poisson count at (" +
            t.to_string() +
            ", " +
            f.to_string() +
            ") must be non-negative, got " +
            row[f].to_string(),
          ),
        )
      }
    }
    for c in 0..<nc {
      let mut ll = 0.0
      let mut impossible = false
      for f in 0..<nf {
        let k = row[f]
        let lam = self.lambdas[c][f]
        if lam == 0.0 {
          if k > 0 {
            impossible = true
            break
          }
        } else {
          ll += k.to_double() * @math.ln(lam) - lam - log_factorial(k)
        }
      }
      out[t][c] = if impossible { @double.neg_infinity } else { ll }
    }
  }
  Ok(out)
}

///|
fn slice_int2d_obs(
  obs : Array[Array[Int32]],
  start : Int32,
  end : Int32,
) -> Array[Array[Int32]] {
  Array::makei(end - start, fn(i) { obs[start + i] })
}

///|
/// Compute total log-likelihood `log P(obs | model)`.
pub fn PoissonHMM::score(
  self : PoissonHMM,
  obs : Array[Array[Int32]],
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
    let sub = slice_int2d_obs(obs, s, e)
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
/// Compute total log-likelihood and per-frame state posteriors.
pub fn PoissonHMM::score_samples(
  self : PoissonHMM,
  obs : Array[Array[Int32]],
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
    let sub = slice_int2d_obs(obs, s, e)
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
/// Return per-frame state posterior probabilities `gamma[t][i]`.
pub fn PoissonHMM::predict_proba(
  self : PoissonHMM,
  obs : Array[Array[Int32]],
  lengths? : Array[Int32],
) -> Result[Array[Array[Double]], HmmError] {
  match self.score_samples(obs, lengths?) {
    Ok(r) => Ok(r.posteriors)
    Err(e) => Err(e)
  }
}

///|
/// Return causal online filtered state probabilities `P(z_t = i | x_0..x_t)` without
/// future lookahead (suitable for real-time traffic/event-rate monitoring).
pub fn PoissonHMM::filter_proba(
  self : PoissonHMM,
  obs : Array[Array[Int32]],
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
    let sub = slice_int2d_obs(obs, s, e)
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
/// Decode optimal hidden state sequence via Viterbi (default) or MAP.
pub fn PoissonHMM::decode(
  self : PoissonHMM,
  obs : Array[Array[Int32]],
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
    let sub = slice_int2d_obs(obs, s, e)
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
/// Return decoded state sequence indices.
pub fn PoissonHMM::predict(
  self : PoissonHMM,
  obs : Array[Array[Int32]],
  lengths? : Array[Int32],
  algorithm~ : DecodeAlgorithm = Viterbi,
) -> Result[Array[Int32], HmmError] {
  match self.decode(obs, lengths?, algorithm~) {
    Ok(r) => Ok(r.states)
    Err(e) => Err(e)
  }
}

///|
/// Fit `PoissonHMM` parameters by Baum-Welch EM with optional Gamma prior and
/// selective parameter freezing (`params` flags `"s"`, `"t"`, `"l"`).
pub fn PoissonHMM::fit(
  self : PoissonHMM,
  obs : Array[Array[Int32]],
  lengths? : Array[Int32],
  options~ : FitOptions = FitOptions::default(params="stl"),
) -> Result[(PoissonHMM, FitHistory), HmmError] {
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
  let nc = self.n_components
  let nf = self.n_features
  for t in 0..<obs.length() {
    if obs[t].length() != nf {
      return Err(
        InvalidDimension(
          "observation row " +
          t.to_string() +
          " must have length " +
          nf.to_string(),
        ),
      )
    }
    for f in 0..<nf {
      if obs[t][f] < 0 {
        return Err(InvalidObservation("Poisson counts must be non-negative"))
      }
    }
  }
  let rng = Rng::new(options.seed)
  let (init_s, init_t) = init_start_and_trans(
    self.startprob,
    self.transmat,
    options.init_params,
    rng,
  )
  let init_l : Array[Array[Double]] = if has_param(options.init_params, "l") {
    let obs_f : Array[Array[Double]] = Array::makei(obs.length(), fn(t) {
      Array::makei(nf, fn(f) { obs[t][f].to_double() })
    })
    let centroids = kmeans_pp(obs_f, nc, rng)
    Array::makei(nc, fn(c) {
      Array::makei(nf, fn(f) { centroids[c][f].max(self.min_lambda).max(0.1) })
    })
  } else {
    Array::makei(nc, fn(c) { self.lambdas[c].copy() })
  }
  let mut cur : PoissonHMM = {
    ..self,
    startprob: init_s,
    transmat: init_t,
    lambdas: init_l,
  }
  let lls : Array[Double] = []
  let mut converged = false
  let mut iters_done = 0
  for _ in 0..<options.n_iter {
    let start_stats = Array::make(nc, 0.0)
    let trans_stats : Array[Array[Double]] = Array::makei(nc, fn(_) {
      Array::make(nc, 0.0)
    })
    let post_sum = Array::make(nc, 0.0)
    let obs_sum : Array[Array[Double]] = Array::makei(nc, fn(_) {
      Array::make(nf, 0.0)
    })
    let mut curr_ll = 0.0
    for sl in slices {
      let (s, e) = sl
      let sub = slice_int2d_obs(obs, s, e)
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
        for c in 0..<nc {
          let g = post[t][c]
          post_sum[c] += g
          for f in 0..<nf {
            obs_sum[c][f] += g * sub[t][f].to_double()
          }
        }
      }
    }
    lls.push(curr_ll)
    iters_done += 1
    let (new_s, new_t) = mstep_start_and_trans(
      cur.startprob,
      cur.transmat,
      start_stats,
      trans_stats,
      options,
    )
    let new_l : Array[Array[Double]] = Array::makei(nc, fn(c) {
      cur.lambdas[c].copy()
    })
    if has_param(options.params, "l") {
      let mut total_post = 0.0
      for p in post_sum {
        total_post += p
      }
      let use_prior = cur.lambdas_prior > 0.0 || cur.lambdas_weight > 0.0
      for c in 0..<nc {
        if post_sum[c] > 1.0e-15 {
          for f in 0..<nf {
            let y_bar = obs_sum[c][f] / post_sum[c]
            let raw = if use_prior {
              (cur.lambdas_prior + total_post * y_bar) /
              (cur.lambdas_weight + total_post)
            } else {
              y_bar
            }
            new_l[c][f] = raw.max(cur.min_lambda)
          }
        }
      }
    }
    cur = { ..cur, startprob: new_s, transmat: new_t, lambdas: new_l, }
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
/// Fit `PoissonHMM` across `n_restarts` deterministic seeds (`options.seed + k`)
/// and return the candidate with the highest finite log-likelihood.
pub fn PoissonHMM::fit_best(
  self : PoissonHMM,
  obs : Array[Array[Int32]],
  lengths? : Array[Int32],
  n_restarts~ : Int32 = 5,
  options~ : FitOptions = FitOptions::default(params="stl", init_params="stl"),
) -> Result[(PoissonHMM, FitHistory), HmmError] {
  if n_restarts <= 0 {
    return Err(InvalidParameter("n_restarts must be positive"))
  }
  let mut best : (PoissonHMM, FitHistory)? = None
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
/// Generate synthetic `(observations, states)` from `PoissonHMM` deterministically.
pub fn PoissonHMM::sample(
  self : PoissonHMM,
  n_samples : Int32,
  seed~ : UInt64 = 42UL,
  initial_state? : Int32,
) -> Result[(Array[Array[Int32]], Array[Int32]), HmmError] {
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
  let obs : Array[Array[Int32]] = []
  let states = Array::make(n_samples, 0)
  for t in 0..<n_samples {
    if t > 0 {
      state = rng.sample_categorical(self.transmat[state])
    }
    states[t] = state
    let row = Array::makei(self.n_features, fn(f) {
      rng.sample_poisson(self.lambdas[state][f])
    })
    obs.push(row)
  }
  Ok((obs, states))
}

///|
/// Akaike Information Criterion for `PoissonHMM`.
pub fn PoissonHMM::aic(
  self : PoissonHMM,
  obs : Array[Array[Int32]],
  lengths? : Array[Int32],
) -> Result[Double, HmmError] {
  let ll = match self.score(obs, lengths?) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  Ok(-2.0 * ll + 2.0 * self.n_free_params().to_double())
}

///|
/// Bayesian Information Criterion for `PoissonHMM`.
pub fn PoissonHMM::bic(
  self : PoissonHMM,
  obs : Array[Array[Int32]],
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
/// Stationary state occupancy distribution of `PoissonHMM`.
pub fn PoissonHMM::stationary_distribution(
  self : PoissonHMM,
) -> Result[Array[Double], HmmError] {
  match self.validate() {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  compute_stationary_distribution(self.transmat)
}

///|
/// Compute an independent probability-conservation and EM-monotonicity audit certificate.
pub fn PoissonHMM::audit(
  self : PoissonHMM,
  obs : Array[Array[Int32]],
  lengths? : Array[Int32],
  history? : FitHistory,
) -> Result[HmmAuditCertificate, HmmError] {
  match self.validate() {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  let slices = match split_lengths(obs.length(), lengths) {
    Ok(s) => s
    Err(e) => return Err(e)
  }
  let seq_log_ems : Array[Array[Array[Double]]] = []
  for sl in slices {
    let (s, e) = sl
    let sub = slice_int2d_obs(obs, s, e)
    let log_em = match self.compute_log_likelihood(sub) {
      Ok(v) => v
      Err(err) => return Err(err)
    }
    seq_log_ems.push(log_em)
  }
  build_audit_certificate(
    "poisson",
    self.n_components,
    self.n_features,
    self.startprob,
    self.transmat,
    seq_log_ems,
    0.0,
    true,
    self.n_free_params(),
    history,
  )
}

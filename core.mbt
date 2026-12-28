///|
/// Validate `lengths` against `total_len` and return `(start, end)` half-open slices.
/// When `lengths` is `None`, treats the entire observation array as a single sequence.
pub fn split_lengths(
  total_len : Int32,
  lengths : Array[Int32]?,
) -> Result[Array[(Int32, Int32)], HmmError] {
  if total_len <= 0 {
    return Err(InvalidObservation("observation sequence must be non-empty"))
  }
  match lengths {
    None => Ok([(0, total_len)])
    Some(lens) => {
      if lens.is_empty() {
        return Err(InvalidLengths("lengths array must be non-empty"))
      }
      let slices : Array[(Int32, Int32)] = []
      let mut offset = 0
      for idx in 0..<lens.length() {
        let len = lens[idx]
        if len <= 0 {
          return Err(
            InvalidLengths(
              "sequence length at index " +
              idx.to_string() +
              " must be positive, got " +
              len.to_string(),
            ),
          )
        }
        slices.push((offset, offset + len))
        offset += len
      }
      if offset != total_len {
        return Err(
          InvalidLengths(
            "sum of lengths (" +
            offset.to_string() +
            ") does not match number of observations (" +
            total_len.to_string() +
            ")",
          ),
        )
      }
      Ok(slices)
    }
  }
}

///|
/// Validate that `v` is a probability simplex of expected length `expected_len`
/// (finite, non-negative, summing to `1.0` within `tol`). Returns `|sum(v) - 1|`.
pub fn validate_simplex(
  v : Array[Double],
  expected_len : Int32,
  name : String,
  tol~ : Double = 1.0e-5,
) -> Result[Double, HmmError] {
  if v.length() != expected_len {
    return Err(
      InvalidDimension(
        name +
        " must have length " +
        expected_len.to_string() +
        ", got " +
        v.length().to_string(),
      ),
    )
  }
  let mut sum = 0.0
  for i in 0..<v.length() {
    let p = v[i]
    if !is_finite(p) {
      return Err(InvalidProbability(name + " contains NaN or infinity"))
    }
    if p < -1.0e-12 {
      return Err(
        InvalidProbability(
          name +
          "[" +
          i.to_string() +
          "] must be non-negative, got " +
          p.to_string(),
        ),
      )
    }
    sum += p
  }
  let err = (sum - 1.0).abs()
  if err > tol {
    return Err(
      InvalidProbability(name + " must sum to 1.0, got " + sum.to_string()),
    )
  }
  Ok(err)
}

///|
/// Validate that `mat` is a `(rows x cols)` row-stochastic matrix.
/// Returns `max_i |sum_j mat[i][j] - 1|`.
pub fn validate_row_stochastic(
  mat : Array[Array[Double]],
  rows : Int32,
  cols : Int32,
  name : String,
  tol~ : Double = 1.0e-5,
) -> Result[Double, HmmError] {
  if mat.length() != rows {
    return Err(
      InvalidDimension(
        name +
        " must have " +
        rows.to_string() +
        " rows, got " +
        mat.length().to_string(),
      ),
    )
  }
  let mut max_err = 0.0
  for i in 0..<rows {
    let row_err = match
      validate_simplex(mat[i], cols, name + "[" + i.to_string() + "]", tol~) {
      Ok(e) => e
      Err(err) => return Err(err)
    }
    if row_err > max_err {
      max_err = row_err
    }
  }
  Ok(max_err)
}

///|
fn validate_param_flags(
  flags : String,
  field_name : String,
) -> Result[Unit, HmmError] {
  for ch in flags {
    match ch {
      's' | 't' | 'e' | 'm' | 'c' | 'w' | 'l' => ()
      _ =>
        return Err(
          InvalidParameter(
            field_name +
            " contains unknown parameter flag '" +
            ch.to_string() +
            "' (allowed: s, t, e, m, c, w, l)",
          ),
        )
    }
  }
  Ok(())
}

///|
/// Validate `FitOptions` hyperparameters before running EM.
pub fn validate_fit_options(opts : FitOptions) -> Result[Unit, HmmError] {
  if opts.n_iter <= 0 {
    return Err(InvalidParameter("n_iter must be positive"))
  }
  if !is_finite(opts.tol) || opts.tol < 0.0 {
    return Err(InvalidParameter("tol must be finite and >= 0"))
  }
  if !is_finite(opts.startprob_prior) || opts.startprob_prior <= 0.0 {
    return Err(InvalidParameter("startprob_prior must be finite and > 0"))
  }
  if !is_finite(opts.transmat_prior) || opts.transmat_prior <= 0.0 {
    return Err(InvalidParameter("transmat_prior must be finite and > 0"))
  }
  match validate_param_flags(opts.params, "params") {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  match validate_param_flags(opts.init_params, "init_params") {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  Ok(())
}

///|
/// Validate that `transmat` is `(n_components x n_components)` before lattice indexing.
fn validate_transmat_shape(
  transmat : Array[Array[Double]],
  n_components : Int32,
) -> Result[Unit, HmmError] {
  if transmat.length() != n_components {
    return Err(
      InvalidDimension(
        "transmat must have " +
        n_components.to_string() +
        " rows, got " +
        transmat.length().to_string(),
      ),
    )
  }
  for i in 0..<n_components {
    if transmat[i].length() != n_components {
      return Err(
        InvalidDimension(
          "transmat row " +
          i.to_string() +
          " must have length " +
          n_components.to_string() +
          ", got " +
          transmat[i].length().to_string(),
        ),
      )
    }
  }
  Ok(())
}

///|
/// Validate the shape and finiteness (no NaN or +infinity) of a log-emission matrix.
fn validate_log_frameprob(
  log_frameprob : Array[Array[Double]],
  n_components : Int32,
) -> Result[Unit, HmmError] {
  if log_frameprob.is_empty() {
    return Err(InvalidObservation("log_frameprob must be non-empty"))
  }
  for t in 0..<log_frameprob.length() {
    if log_frameprob[t].length() != n_components {
      return Err(
        InvalidDimension(
          "log_frameprob row " +
          t.to_string() +
          " must have length " +
          n_components.to_string(),
        ),
      )
    }
    for i in 0..<n_components {
      let v = log_frameprob[t][i]
      if v.is_nan() || v == @double.infinity {
        return Err(NumericalError("log_frameprob contains NaN or +infinity"))
      }
    }
  }
  Ok(())
}

///|
/// Log-space Forward algorithm computing `alpha[t][j] = log P(x_0..x_t, z_t = j)`
/// and total sequence log-likelihood `log P(X) = logsumexp_j alpha[T-1][j]`.
pub fn forward_log(
  startprob : Array[Double],
  transmat : Array[Array[Double]],
  log_frameprob : Array[Array[Double]],
) -> Result[ForwardResult, HmmError] {
  let n_comp = startprob.length()
  if n_comp == 0 {
    return Err(InvalidDimension("n_components must be positive"))
  }
  match validate_transmat_shape(transmat, n_comp) {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  match validate_log_frameprob(log_frameprob, n_comp) {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  let n_samples = log_frameprob.length()
  let log_start = Array::makei(n_comp, fn(i) { safe_log(startprob[i]) })
  let log_trans : Array[Array[Double]] = Array::makei(n_comp, fn(i) {
    Array::makei(n_comp, fn(j) { safe_log(transmat[i][j]) })
  })
  let fwd : Array[Array[Double]] = Array::makei(n_samples, fn(_) {
    Array::make(n_comp, @double.neg_infinity)
  })
  for j in 0..<n_comp {
    fwd[0][j] = log_start[j] + log_frameprob[0][j]
  }
  let buf = Array::make(n_comp, @double.neg_infinity)
  for t in 1..<n_samples {
    for j in 0..<n_comp {
      for i in 0..<n_comp {
        buf[i] = fwd[t - 1][i] + log_trans[i][j]
      }
      fwd[t][j] = logsumexp(buf) + log_frameprob[t][j]
    }
  }
  let log_prob = logsumexp(fwd[n_samples - 1])
  Ok({ log_prob, fwd_lattice: fwd, })
}

///|
/// Log-space Backward algorithm computing `beta[t][i] = log P(x_{t+1}..x_{T-1} | z_t = i)`.
pub fn backward_log(
  transmat : Array[Array[Double]],
  log_frameprob : Array[Array[Double]],
) -> Result[Array[Array[Double]], HmmError] {
  let n_comp = transmat.length()
  if n_comp == 0 {
    return Err(InvalidDimension("n_components must be positive"))
  }
  match validate_transmat_shape(transmat, n_comp) {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  match validate_log_frameprob(log_frameprob, n_comp) {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  let n_samples = log_frameprob.length()
  let log_trans : Array[Array[Double]] = Array::makei(n_comp, fn(i) {
    Array::makei(n_comp, fn(j) { safe_log(transmat[i][j]) })
  })
  let bwd : Array[Array[Double]] = Array::makei(n_samples, fn(_) {
    Array::make(n_comp, 0.0)
  })
  // bwd[T - 1][i] = 0.0 (log(1))
  let buf = Array::make(n_comp, @double.neg_infinity)
  for step in 1..<n_samples {
    let t = n_samples - 1 - step
    for i in 0..<n_comp {
      for j in 0..<n_comp {
        buf[j] = log_trans[i][j] + log_frameprob[t + 1][j] + bwd[t + 1][j]
      }
      bwd[t][i] = logsumexp(buf)
    }
  }
  Ok(bwd)
}

///|
/// Compute total sequence log-likelihood from the Backward lattice:
/// `logsumexp_i (log startprob[i] + log_frameprob[0][i] + bwd[0][i])`.
pub fn backward_total_logprob(
  startprob : Array[Double],
  log_frameprob : Array[Array[Double]],
  bwd_lattice : Array[Array[Double]],
) -> Double {
  let n_comp = startprob.length()
  let buf = Array::makei(n_comp, fn(i) {
    safe_log(startprob[i]) + log_frameprob[0][i] + bwd_lattice[0][i]
  })
  logsumexp(buf)
}

///|
/// Compute causal online filtered state probabilities `P(z_t = i | x_0..x_t)` directly
/// from the log-space Forward lattice `alpha[t][i]` without future lookahead.
/// At the final frame `t = T - 1`, `filtered[T - 1]` coincides exactly with the smoothed
/// posterior `gamma[T - 1]`.
pub fn compute_filtered_log(
  fwd_lattice : Array[Array[Double]],
) -> Array[Array[Double]] {
  let n_samples = fwd_lattice.length()
  if n_samples == 0 || fwd_lattice[0].is_empty() {
    return []
  }
  let n_comp = fwd_lattice[0].length()
  let filtered : Array[Array[Double]] = Array::makei(n_samples, fn(_) {
    Array::make(n_comp, 0.0)
  })
  let buf = Array::make(n_comp, @double.neg_infinity)
  for t in 0..<n_samples {
    if fwd_lattice[t].length() != n_comp {
      continue
    }
    for i in 0..<n_comp {
      buf[i] = fwd_lattice[t][i]
    }
    let lse = log_normalize_inplace(buf)
    if is_finite(lse) {
      for i in 0..<n_comp {
        filtered[t][i] = if buf[i] == @double.neg_infinity {
          0.0
        } else {
          @math.exp(buf[i])
        }
      }
    }
  }
  filtered
}

///|
/// Compute the 1-step-ahead predictive state distribution `P(z_{t+1} = j | x_0..x_t) = sum_i filtered[i] * A[i][j]`.
pub fn predict_next_state_proba(
  filtered_state_proba : Array[Double],
  transmat : Array[Array[Double]],
) -> Result[Array[Double], HmmError] {
  let n = filtered_state_proba.length()
  if n == 0 {
    return Err(InvalidDimension("filtered_state_proba must be non-empty"))
  }
  match validate_transmat_shape(transmat, n) {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  let out = Array::make(n, 0.0)
  for i in 0..<n {
    let p = filtered_state_proba[i]
    if !is_finite(p) || p < -1.0e-12 {
      return Err(
        InvalidProbability(
          "filtered_state_proba must be finite and non-negative",
        ),
      )
    }
    for j in 0..<n {
      out[j] += p * transmat[i][j]
    }
  }
  Ok(out)
}

///|
/// Compute state posterior probabilities `gamma[t][i] = P(z_t = i | X)`
/// from forward and backward log lattices in log space.
pub fn compute_posteriors_log(
  fwd_lattice : Array[Array[Double]],
  bwd_lattice : Array[Array[Double]],
) -> Array[Array[Double]] {
  let n_samples = fwd_lattice.length()
  if n_samples == 0 ||
    bwd_lattice.length() != n_samples ||
    fwd_lattice[0].is_empty() {
    return []
  }
  let n_comp = fwd_lattice[0].length()
  let post : Array[Array[Double]] = Array::makei(n_samples, fn(_) {
    Array::make(n_comp, 0.0)
  })
  let log_gamma = Array::make(n_comp, @double.neg_infinity)
  for t in 0..<n_samples {
    if fwd_lattice[t].length() != n_comp || bwd_lattice[t].length() != n_comp {
      continue
    }
    for i in 0..<n_comp {
      log_gamma[i] = fwd_lattice[t][i] + bwd_lattice[t][i]
    }
    let lse = log_normalize_inplace(log_gamma)
    if is_finite(lse) {
      for i in 0..<n_comp {
        post[t][i] = if log_gamma[i] == @double.neg_infinity {
          0.0
        } else {
          @math.exp(log_gamma[i])
        }
      }
    }
  }
  post
}

///|
/// Compute summed pairwise transition posteriors `xi_sum[i][j] = sum_{t=0}^{T-2} xi_t(i, j)`
/// in log space, and simultaneously return the maximum marginal conservation residual
/// `max_{t < T-1, i} |sum_j xi_t(i, j) - gamma_t(i)|`.
pub fn compute_xi_sum_log(
  fwd_lattice : Array[Array[Double]],
  transmat : Array[Array[Double]],
  bwd_lattice : Array[Array[Double]],
  log_frameprob : Array[Array[Double]],
  posteriors : Array[Array[Double]],
) -> (Array[Array[Double]], Double) {
  let n_samples = fwd_lattice.length()
  let n_comp = transmat.length()
  let xi_sum : Array[Array[Double]] = Array::makei(n_comp, fn(_) {
    Array::make(n_comp, 0.0)
  })
  if n_samples <= 1 {
    return (xi_sum, 0.0)
  }
  let log_prob = logsumexp(fwd_lattice[n_samples - 1])
  if !is_finite(log_prob) {
    return (xi_sum, @double.infinity)
  }
  let log_trans : Array[Array[Double]] = Array::makei(n_comp, fn(i) {
    Array::makei(n_comp, fn(j) { safe_log(transmat[i][j]) })
  })
  let log_xi_acc : Array[Array[Double]] = Array::makei(n_comp, fn(_) {
    Array::make(n_comp, @double.neg_infinity)
  })
  let mut max_marginal_err = 0.0
  for t in 0..<(n_samples - 1) {
    for i in 0..<n_comp {
      let mut row_sum = 0.0
      for j in 0..<n_comp {
        let log_xi = fwd_lattice[t][i] +
          log_trans[i][j] +
          log_frameprob[t + 1][j] +
          bwd_lattice[t + 1][j] -
          log_prob
        if is_finite(log_xi) {
          log_xi_acc[i][j] = logaddexp(log_xi_acc[i][j], log_xi)
          row_sum += @math.exp(log_xi)
        }
      }
      let err = (row_sum - posteriors[t][i]).abs()
      if err > max_marginal_err {
        max_marginal_err = err
      }
    }
  }
  for i in 0..<n_comp {
    for j in 0..<n_comp {
      xi_sum[i][j] = if log_xi_acc[i][j] == @double.neg_infinity {
        0.0
      } else {
        @math.exp(log_xi_acc[i][j])
      }
    }
  }
  (xi_sum, max_marginal_err)
}

///|
/// Log-space Viterbi dynamic programming decoder for a single observation sequence.
/// Returns the exact maximum joint log-probability `log P(X, Z*)` and optimal state path.
pub fn viterbi_log(
  startprob : Array[Double],
  transmat : Array[Array[Double]],
  log_frameprob : Array[Array[Double]],
) -> Result[DecodeResult, HmmError] {
  let n_comp = startprob.length()
  if n_comp == 0 {
    return Err(InvalidDimension("n_components must be positive"))
  }
  match validate_transmat_shape(transmat, n_comp) {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  match validate_log_frameprob(log_frameprob, n_comp) {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  let n_samples = log_frameprob.length()
  let log_start = Array::makei(n_comp, fn(i) { safe_log(startprob[i]) })
  let log_trans : Array[Array[Double]] = Array::makei(n_comp, fn(i) {
    Array::makei(n_comp, fn(j) { safe_log(transmat[i][j]) })
  })
  let viterbi : Array[Array[Double]] = Array::makei(n_samples, fn(_) {
    Array::make(n_comp, @double.neg_infinity)
  })
  let backptr : Array[Array[Int32]] = Array::makei(n_samples, fn(_) {
    Array::make(n_comp, 0)
  })
  for j in 0..<n_comp {
    viterbi[0][j] = log_start[j] + log_frameprob[0][j]
  }
  for t in 1..<n_samples {
    for j in 0..<n_comp {
      let mut best_val = @double.neg_infinity
      let mut best_prev = 0
      for i in 0..<n_comp {
        let cand = viterbi[t - 1][i] + log_trans[i][j]
        if cand > best_val {
          best_val = cand
          best_prev = i
        }
      }
      viterbi[t][j] = best_val + log_frameprob[t][j]
      backptr[t][j] = best_prev
    }
  }
  let mut best_last = 0
  let mut best_logprob = @double.neg_infinity
  for i in 0..<n_comp {
    if viterbi[n_samples - 1][i] > best_logprob {
      best_logprob = viterbi[n_samples - 1][i]
      best_last = i
    }
  }
  let states = Array::make(n_samples, 0)
  states[n_samples - 1] = best_last
  for step in 1..<n_samples {
    let t = n_samples - 1 - step
    states[t] = backptr[t + 1][states[t + 1]]
  }
  Ok({ log_prob: best_logprob, states, algorithm: Viterbi, })
}

///|
/// Maximum A Posteriori (MAP) per-frame decoding from state posteriors `gamma`.
/// Matches `hmmlearn`: `states[t] = argmax_i gamma[t][i]`, `log_prob = sum_t max_i gamma[t][i]`.
pub fn map_decode(posteriors : Array[Array[Double]]) -> DecodeResult {
  let n_samples = posteriors.length()
  let states = Array::make(n_samples, 0)
  let mut score_sum = 0.0
  for t in 0..<n_samples {
    let row = posteriors[t]
    if row.is_empty() {
      continue
    }
    let mut best_i = 0
    let mut best_p = row[0]
    for i in 1..<row.length() {
      if row[i] > best_p {
        best_p = row[i]
        best_i = i
      }
    }
    states[t] = best_i
    score_sum += best_p
  }
  { log_prob: score_sum, states, algorithm: Map, }
}

///|
/// Helper: test whether `params` string contains ASCII flag `flag`.
pub fn has_param(params : String, flag : String) -> Bool {
  params.contains(flag)
}

///|
/// Shared M-step update for `startprob` and `transmat` with Dirichlet priors,
/// selective parameter freezing (`params`), structural-zero preservation, and optional `min_prob`.
pub fn mstep_start_and_trans(
  old_start : Array[Double],
  old_trans : Array[Array[Double]],
  start_stats : Array[Double],
  trans_stats : Array[Array[Double]],
  opts : FitOptions,
  min_prob~ : Double = 0.0,
) -> (Array[Double], Array[Array[Double]]) {
  let n = old_start.length()
  let new_start = old_start.copy()
  if has_param(opts.params, "s") {
    for i in 0..<n {
      if old_start[i] == 0.0 && min_prob <= 0.0 {
        new_start[i] = 0.0
      } else {
        let raw = opts.startprob_prior - 1.0 + start_stats[i]
        new_start[i] = raw.max(min_prob)
      }
    }
    if !normalize_inplace(new_start) {
      for i in 0..<n {
        new_start[i] = old_start[i]
      }
    }
  }
  let new_trans : Array[Array[Double]] = Array::makei(n, fn(i) {
    old_trans[i].copy()
  })
  if has_param(opts.params, "t") {
    for i in 0..<n {
      let row = Array::make(n, 0.0)
      for j in 0..<n {
        if old_trans[i][j] == 0.0 && min_prob <= 0.0 {
          row[j] = 0.0
        } else {
          let raw = opts.transmat_prior - 1.0 + trans_stats[i][j]
          row[j] = raw.max(min_prob)
        }
      }
      if normalize_inplace(row) {
        new_trans[i] = row
      }
    }
  }
  (new_start, new_trans)
}

///|
/// Deterministic Dirichlet-like random simplex row drawn from `rng`.
pub fn random_simplex(n : Int32, rng : Rng) -> Array[Double] {
  let out = Array::makei(n, fn(_) { 0.1 + rng.next_uniform() })
  ignore(normalize_inplace(out))
  out
}

///|
/// Initialize `startprob` and `transmat` if `'s'` / `'t'` are in `init_params`.
pub fn init_start_and_trans(
  old_start : Array[Double],
  old_trans : Array[Array[Double]],
  init_params : String,
  rng : Rng,
) -> (Array[Double], Array[Array[Double]]) {
  let n = old_start.length()
  let s = if has_param(init_params, "s") {
    random_simplex(n, rng)
  } else {
    old_start.copy()
  }
  let t : Array[Array[Double]] = if has_param(init_params, "t") {
    Array::makei(n, fn(_) { random_simplex(n, rng) })
  } else {
    Array::makei(n, fn(i) { old_trans[i].copy() })
  }
  (s, t)
}

///|
/// Evaluate EM monotonicity from an array of log-likelihoods.
/// Returns `(monotone, max_drop)`. Non-finite log-likelihoods fail closed (`(false, +inf)`).
pub fn check_em_trace_monotonicity(lls : Array[Double]) -> (Bool, Double) {
  for v in lls {
    if !is_finite(v) {
      return (false, @double.infinity)
    }
  }
  let mut monotone = true
  let mut max_drop = 0.0
  for k in 1..<lls.length() {
    let prev = lls[k - 1]
    let curr = lls[k]
    let drop = prev - curr
    if drop > max_drop {
      max_drop = drop
    }
    let tol = 1.0e-7 * prev.abs().max(1.0)
    if drop > tol {
      monotone = false
    }
  }
  (monotone, max_drop)
}

///|
/// Compute a complete `HmmAuditCertificate` given validated model parameters,
/// per-sequence log-emission matrices, optional `FitHistory`, and parameter count.
pub fn build_audit_certificate(
  model_kind : String,
  n_components : Int32,
  n_features : Int32,
  startprob : Array[Double],
  transmat : Array[Array[Double]],
  seq_log_emissions : Array[Array[Array[Double]]],
  max_emission_norm_error : Double,
  covariance_spd_ok : Bool,
  n_free_params : Int32,
  history : FitHistory?,
) -> Result[HmmAuditCertificate, HmmError] {
  if seq_log_emissions.is_empty() {
    return Err(
      InvalidObservation("audit requires at least one observation sequence"),
    )
  }
  let start_err = match
    validate_simplex(startprob, n_components, "startprob", tol=1.0) {
    Ok(e) => e
    Err(e) => return Err(e)
  }
  let trans_err = match
    validate_row_stochastic(
      transmat,
      n_components,
      n_components,
      "transmat",
      tol=1.0,
    ) {
    Ok(e) => e
    Err(e) => return Err(e)
  }
  let mut total_ll = 0.0
  let mut total_samples = 0
  let mut max_post_err = 0.0
  let mut max_xi_err = 0.0
  let mut max_fb_err = 0.0
  for log_em in seq_log_emissions {
    if log_em.is_empty() {
      return Err(InvalidObservation("audit sequence must be non-empty"))
    }
    total_samples += log_em.length()
    let fwd_res = match forward_log(startprob, transmat, log_em) {
      Ok(r) => r
      Err(e) => return Err(e)
    }
    let bwd = match backward_log(transmat, log_em) {
      Ok(b) => b
      Err(e) => return Err(e)
    }
    let bwd_ll = backward_total_logprob(startprob, log_em, bwd)
    total_ll += fwd_res.log_prob
    if is_finite(fwd_res.log_prob) && is_finite(bwd_ll) {
      let fb_err = (fwd_res.log_prob - bwd_ll).abs()
      if fb_err > max_fb_err {
        max_fb_err = fb_err
      }
    } else {
      max_fb_err = @double.infinity
    }
    let post = compute_posteriors_log(fwd_res.fwd_lattice, bwd)
    for t in 0..<post.length() {
      let mut s = 0.0
      for i in 0..<n_components {
        s += post[t][i]
      }
      let pe = (s - 1.0).abs()
      if pe > max_post_err {
        max_post_err = pe
      }
    }
    let (_, xi_err) = compute_xi_sum_log(
      fwd_res.fwd_lattice,
      transmat,
      bwd,
      log_em,
      post,
    )
    if xi_err > max_xi_err {
      max_xi_err = xi_err
    }
  }
  let (em_monotone, em_max_drop) = match history {
    None => (true, 0.0)
    Some(h) => (h.monotone, h.max_drop)
  }
  let aic_val = -2.0 * total_ll + 2.0 * n_free_params.to_double()
  let bic_val = -2.0 * total_ll +
    n_free_params.to_double() * @math.ln(total_samples.to_double())
  let tol = 1.0e-8
  let certified = total_samples > 0 &&
    is_finite(total_ll) &&
    is_finite(aic_val) &&
    is_finite(bic_val) &&
    start_err < tol &&
    trans_err < tol &&
    max_emission_norm_error < tol &&
    covariance_spd_ok &&
    max_post_err < tol &&
    max_xi_err < tol &&
    max_fb_err < tol &&
    em_monotone
  Ok({
    model_kind,
    n_components,
    n_features,
    n_samples: total_samples,
    n_sequences: seq_log_emissions.length(),
    startprob_sum_error: start_err,
    max_transmat_row_error: trans_err,
    max_emission_norm_error,
    covariance_spd_ok,
    max_posterior_sum_error: max_post_err,
    max_xi_marginal_error: max_xi_err,
    forward_backward_logprob_error: max_fb_err,
    em_monotone,
    em_max_drop,
    log_likelihood: total_ll,
    aic: aic_val,
    bic: bic_val,
    certified,
  })
}

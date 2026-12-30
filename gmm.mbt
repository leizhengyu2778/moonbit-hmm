///|
/// Covariance storage variants for `GMMHMM`, matching `hmmlearn.hmm.GMMHMM`.
#derive(Debug, Eq, ToJson)
pub(all) enum GmmCovars {
  /// Shape `(n_components, n_mix)`.
  GmmSphericalCov(Array[Array[Double]])
  /// Shape `(n_components, n_mix, n_features)`.
  GmmDiagCov(Array[Array[Array[Double]]])
  /// Shape `(n_components, n_mix, n_features, n_features)`.
  GmmFullCov(Array[Array[Array[Array[Double]]]])
  /// Shape `(n_components, n_features, n_features)` (shared across mixtures within each state).
  GmmTiedCov(Array[Array[Array[Double]]])
}

///|
/// Return the `CovarianceType` tag of a `GmmCovars` payload.
pub fn GmmCovars::cov_type(self : GmmCovars) -> CovarianceType {
  match self {
    GmmSphericalCov(_) => Spherical
    GmmDiagCov(_) => Diag
    GmmFullCov(_) => Full
    GmmTiedCov(_) => Tied
  }
}

///|
fn clone_mat4(
  m : Array[Array[Array[Array[Double]]]],
) -> Array[Array[Array[Array[Double]]]] {
  Array::makei(m.length(), fn(i) { clone_mat3(m[i]) })
}

///|
/// Hidden Markov Model with Gaussian Mixture emissions (`n_mix` components per hidden state),
/// faithfully ported from `hmmlearn.hmm.GMMHMM`.
#derive(Debug, Eq, ToJson)
pub(all) struct GMMHMM {
  n_components : Int32
  n_mix : Int32
  n_features : Int32
  covariance_type : CovarianceType
  startprob : Array[Double]
  transmat : Array[Array[Double]]
  /// Mixture weights per state: shape `(n_components, n_mix)`, rows sum to 1.
  weights : Array[Array[Double]]
  /// Component means: shape `(n_components, n_mix, n_features)`.
  means : Array[Array[Array[Double]]]
  /// Component covariances matching `covariance_type`.
  covars : GmmCovars
  /// Diagonal covariance floor to prevent collapse (default `1e-3`).
  min_covar : Double
  /// Dirichlet prior concentration for `weights` (`1.0` = MLE).
  weights_prior : Double
}

///|
/// Construct and strictly validate a `GMMHMM`.
pub fn GMMHMM::new(
  startprob : Array[Double],
  transmat : Array[Array[Double]],
  weights : Array[Array[Double]],
  means : Array[Array[Array[Double]]],
  covars : GmmCovars,
  min_covar~ : Double = 1.0e-3,
  weights_prior~ : Double = 1.0,
) -> Result[GMMHMM, HmmError] {
  let n_components = startprob.length()
  if n_components <= 0 {
    return Err(InvalidDimension("n_components must be positive"))
  }
  if transmat.length() != n_components {
    return Err(InvalidDimension("transmat row count must equal n_components"))
  }
  if weights.length() != n_components || means.length() != n_components {
    return Err(
      InvalidDimension("weights and means outer length must equal n_components"),
    )
  }
  let n_mix = weights[0].length()
  if n_mix <= 0 {
    return Err(InvalidDimension("n_mix must be positive"))
  }
  if means[0].length() != n_mix {
    return Err(InvalidDimension("means mixture count must equal n_mix"))
  }
  let n_features = means[0][0].length()
  if n_features <= 0 {
    return Err(InvalidDimension("n_features must be positive"))
  }
  let cov_copy = match covars {
    GmmSphericalCov(m) => GmmSphericalCov(clone_mat2(m))
    GmmDiagCov(t) => GmmDiagCov(clone_mat3(t))
    GmmFullCov(q) => GmmFullCov(clone_mat4(q))
    GmmTiedCov(t) => GmmTiedCov(clone_mat3(t))
  }
  let model : GMMHMM = {
    n_components,
    n_mix,
    n_features,
    covariance_type: covars.cov_type(),
    startprob: startprob.copy(),
    transmat: clone_mat2(transmat),
    weights: clone_mat2(weights),
    means: clone_mat3(means),
    covars: cov_copy,
    min_covar,
    weights_prior,
  }
  match model.validate() {
    Ok(_) => Ok(model)
    Err(e) => Err(e)
  }
}

///|
/// Construct a valid template `GMMHMM` (useful before `fit` with `init_params="stmcw"`).
pub fn GMMHMM::uniform(
  n_components : Int32,
  n_mix : Int32,
  n_features : Int32,
  covariance_type~ : CovarianceType = Diag,
  min_covar~ : Double = 1.0e-3,
  weights_prior~ : Double = 1.0,
) -> Result[GMMHMM, HmmError] {
  if n_components <= 0 || n_mix <= 0 || n_features <= 0 {
    return Err(
      InvalidDimension("n_components, n_mix, and n_features must be positive"),
    )
  }
  let ps = 1.0 / n_components.to_double()
  let pw = 1.0 / n_mix.to_double()
  let startprob = Array::make(n_components, ps)
  let transmat : Array[Array[Double]] = Array::makei(n_components, fn(_) {
    Array::make(n_components, ps)
  })
  let weights : Array[Array[Double]] = Array::makei(n_components, fn(_) {
    Array::make(n_mix, pw)
  })
  let means : Array[Array[Array[Double]]] = Array::makei(n_components, fn(c) {
    Array::makei(n_mix, fn(m) {
      Array::make(n_features, (c * n_mix + m).to_double())
    })
  })
  let eye : Array[Array[Double]] = Array::makei(n_features, fn(i) {
    Array::makei(n_features, fn(j) { if i == j { 1.0 } else { 0.0 } })
  })
  let covars = match covariance_type {
    Spherical =>
      GmmSphericalCov(
        Array::makei(n_components, fn(_) { Array::make(n_mix, 1.0) }),
      )
    Diag =>
      GmmDiagCov(
        Array::makei(n_components, fn(_) {
          Array::makei(n_mix, fn(_) { Array::make(n_features, 1.0) })
        }),
      )
    Full =>
      GmmFullCov(
        Array::makei(n_components, fn(_) {
          Array::makei(n_mix, fn(_) { clone_mat2(eye) })
        }),
      )
    Tied => GmmTiedCov(Array::makei(n_components, fn(_) { clone_mat2(eye) }))
  }
  GMMHMM::new(
    startprob,
    transmat,
    weights,
    means,
    covars,
    min_covar~,
    weights_prior~,
  )
}

///|
/// Strictly validate all `GMMHMM` dimensions, simplices, means, and SPD covariances.
pub fn GMMHMM::validate(self : GMMHMM) -> Result[Unit, HmmError] {
  if self.n_components <= 0 || self.n_mix <= 0 || self.n_features <= 0 {
    return Err(
      InvalidDimension("n_components, n_mix, and n_features must be positive"),
    )
  }
  if !is_finite(self.min_covar) || self.min_covar < 0.0 {
    return Err(InvalidParameter("min_covar must be finite and >= 0"))
  }
  if !is_finite(self.weights_prior) || self.weights_prior <= 0.0 {
    return Err(InvalidParameter("weights_prior must be finite and > 0"))
  }
  if self.covars.cov_type() != self.covariance_type {
    return Err(
      InvalidCovariance("covars variant does not match model covariance_type"),
    )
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
      self.weights,
      self.n_components,
      self.n_mix,
      "weights",
    ) {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  if self.means.length() != self.n_components {
    return Err(InvalidDimension("means outer length must equal n_components"))
  }
  for c in 0..<self.n_components {
    if self.means[c].length() != self.n_mix {
      return Err(InvalidDimension("means mixture count must equal n_mix"))
    }
    for m in 0..<self.n_mix {
      if self.means[c][m].length() != self.n_features {
        return Err(
          InvalidDimension("means feature count must equal n_features"),
        )
      }
      for f in 0..<self.n_features {
        if !is_finite(self.means[c][m][f]) {
          return Err(InvalidParameter("means contains NaN or infinity"))
        }
      }
    }
  }
  match self.covars {
    GmmSphericalCov(mat) => {
      if mat.length() != self.n_components {
        return Err(
          InvalidDimension("gmm spherical covars must have n_components rows"),
        )
      }
      for c in 0..<self.n_components {
        if mat[c].length() != self.n_mix {
          return Err(
            InvalidDimension("gmm spherical covars row must have n_mix entries"),
          )
        }
        for m in 0..<self.n_mix {
          if !is_finite(mat[c][m]) || mat[c][m] <= 0.0 {
            return Err(
              InvalidCovariance("gmm spherical variance must be finite and > 0"),
            )
          }
        }
      }
    }
    GmmDiagCov(t) => {
      if t.length() != self.n_components {
        return Err(
          InvalidDimension("gmm diag covars must have n_components states"),
        )
      }
      for c in 0..<self.n_components {
        if t[c].length() != self.n_mix {
          return Err(
            InvalidDimension("gmm diag covars must have n_mix mixtures"),
          )
        }
        for m in 0..<self.n_mix {
          if t[c][m].length() != self.n_features {
            return Err(
              InvalidDimension("gmm diag covars must have n_features entries"),
            )
          }
          for f in 0..<self.n_features {
            if !is_finite(t[c][m][f]) || t[c][m][f] <= 0.0 {
              return Err(
                InvalidCovariance("gmm diag variance must be finite and > 0"),
              )
            }
          }
        }
      }
    }
    GmmFullCov(q) => {
      if q.length() != self.n_components {
        return Err(
          InvalidDimension("gmm full covars must have n_components states"),
        )
      }
      for c in 0..<self.n_components {
        if q[c].length() != self.n_mix {
          return Err(
            InvalidDimension("gmm full covars must have n_mix mixtures"),
          )
        }
        for m in 0..<self.n_mix {
          if q[c][m].length() != self.n_features {
            return Err(
              InvalidDimension(
                "gmm full covar matrix size must equal n_features",
              ),
            )
          }
          match cholesky_lower(q[c][m]) {
            Err(e) => return Err(e)
            Ok(_) => ()
          }
        }
      }
    }
    GmmTiedCov(t) => {
      if t.length() != self.n_components {
        return Err(
          InvalidDimension("gmm tied covars must have n_components matrices"),
        )
      }
      for c in 0..<self.n_components {
        if t[c].length() != self.n_features {
          return Err(
            InvalidDimension("gmm tied covar matrix size must equal n_features"),
          )
        }
        match cholesky_lower(t[c]) {
          Err(e) => return Err(e)
          Ok(_) => ()
        }
      }
    }
  }
  Ok(())
}

///|
/// Number of free scalar parameters in `GMMHMM` (exact degrees of freedom:
/// `nc*(nm - 1)` mixture weights across all `nc` states).
pub fn GMMHMM::n_free_params(self : GMMHMM) -> Int32 {
  let nc = self.n_components
  let nm = self.n_mix
  let nf = self.n_features
  let cov_params = match self.covariance_type {
    Spherical => nc * nm
    Diag => nc * nm * nf
    Full => nc * nm * nf * (nf + 1) / 2
    Tied => nc * nf * (nf + 1) / 2
  }
  nc - 1 + nc * (nc - 1) + nc * (nm - 1) + nc * nm * nf + cov_params
}

///|
/// Compute weighted component log-densities `log(w_{c,m} * N(x_t | mu_{c,m}, cov_{c,m}))`
/// of shape `(T, n_mix)` for a single hidden state `state`.
fn GMMHMM::compute_log_weighted_densities(
  self : GMMHMM,
  obs : Array[Array[Double]],
  state : Int32,
) -> Result[Array[Array[Double]], HmmError] {
  let log_d = match self.covars {
    GmmSphericalCov(mat) =>
      log_mvn_density_spherical(obs, self.means[state], mat[state])
    GmmDiagCov(t) => log_mvn_density_diag(obs, self.means[state], t[state])
    GmmFullCov(q) =>
      log_mvn_density_full(
        obs,
        self.means[state],
        q[state],
        min_covar=self.min_covar.min(1.0e-7),
      )
    GmmTiedCov(t) =>
      log_mvn_density_tied(
        obs,
        self.means[state],
        t[state],
        min_covar=self.min_covar.min(1.0e-7),
      )
  }
  let dens = match log_d {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let log_w = Array::makei(self.n_mix, fn(m) {
    safe_log(self.weights[state][m])
  })
  for t in 0..<obs.length() {
    for m in 0..<self.n_mix {
      dens[t][m] = dens[t][m] + log_w[m]
    }
  }
  Ok(dens)
}

///|
/// Compute per-frame log emission likelihood matrix `(T x N)` by log-sum-exp over mixtures.
pub fn GMMHMM::compute_log_likelihood(
  self : GMMHMM,
  obs : Array[Array[Double]],
) -> Result[Array[Array[Double]], HmmError] {
  match validate_float_obs(obs, self.n_features) {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  let n_samples = obs.length()
  let nc = self.n_components
  let out : Array[Array[Double]] = Array::makei(n_samples, fn(_) {
    Array::make(nc, @double.neg_infinity)
  })
  for c in 0..<nc {
    let log_wd = match self.compute_log_weighted_densities(obs, c) {
      Ok(v) => v
      Err(e) => return Err(e)
    }
    for t in 0..<n_samples {
      out[t][c] = logsumexp(log_wd[t])
    }
  }
  Ok(out)
}

///|
/// Compute total log-likelihood `log P(obs | model)`.
pub fn GMMHMM::score(
  self : GMMHMM,
  obs : Array[Array[Double]],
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
    let sub = slice_float2d_obs(obs, s, e)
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
pub fn GMMHMM::score_samples(
  self : GMMHMM,
  obs : Array[Array[Double]],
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
    let sub = slice_float2d_obs(obs, s, e)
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
pub fn GMMHMM::predict_proba(
  self : GMMHMM,
  obs : Array[Array[Double]],
  lengths? : Array[Int32],
) -> Result[Array[Array[Double]], HmmError] {
  match self.score_samples(obs, lengths?) {
    Ok(r) => Ok(r.posteriors)
    Err(e) => Err(e)
  }
}

///|
/// Return causal online filtered state probabilities `P(z_t = i | x_0..x_t)` without
/// future lookahead (suitable for streaming multimodal regime tracking).
pub fn GMMHMM::filter_proba(
  self : GMMHMM,
  obs : Array[Array[Double]],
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
    let sub = slice_float2d_obs(obs, s, e)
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
pub fn GMMHMM::decode(
  self : GMMHMM,
  obs : Array[Array[Double]],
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
    let sub = slice_float2d_obs(obs, s, e)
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
pub fn GMMHMM::predict(
  self : GMMHMM,
  obs : Array[Array[Double]],
  lengths? : Array[Int32],
  algorithm~ : DecodeAlgorithm = Viterbi,
) -> Result[Array[Int32], HmmError] {
  match self.decode(obs, lengths?, algorithm~) {
    Ok(r) => Ok(r.states)
    Err(e) => Err(e)
  }
}

///|
/// Two-level deterministic K-means++ initialization for GMMHMM means.
fn init_gmm_means(
  obs : Array[Array[Double]],
  nc : Int32,
  nm : Int32,
  rng : Rng,
) -> Array[Array[Array[Double]]] {
  let state_centers = kmeans_pp(obs, nc, rng)
  let buckets : Array[Array[Array[Double]]] = Array::makei(nc, fn(_) { [] })
  for x in obs {
    let mut best_c = 0
    let mut best_d = sq_dist(x, state_centers[0])
    for c in 1..<nc {
      let dd = sq_dist(x, state_centers[c])
      if dd < best_d {
        best_d = dd
        best_c = c
      }
    }
    buckets[best_c].push(x)
  }
  Array::makei(nc, fn(c) {
    if buckets[c].length() >= nm {
      kmeans_pp(buckets[c], nm, rng)
    } else {
      kmeans_pp(obs, nm, rng)
    }
  })
}

///|
fn distribute_gmm_covars(
  emp : Array[Array[Double]],
  cov_type : CovarianceType,
  nc : Int32,
  nm : Int32,
  min_covar : Double,
) -> GmmCovars {
  let nf = emp.length()
  match cov_type {
    Spherical => {
      let mut trace = 0.0
      for i in 0..<nf {
        trace += emp[i][i]
      }
      let v = (trace / nf.to_double()).max(min_covar).max(1.0e-6)
      GmmSphericalCov(Array::makei(nc, fn(_) { Array::make(nm, v) }))
    }
    Diag => {
      let d = Array::makei(nf, fn(i) { emp[i][i].max(min_covar).max(1.0e-6) })
      GmmDiagCov(
        Array::makei(nc, fn(_) { Array::makei(nm, fn(_) { d.copy() }) }),
      )
    }
    Full => {
      let spd = ensure_spd_matrix(emp, min_covar)
      GmmFullCov(
        Array::makei(nc, fn(_) { Array::makei(nm, fn(_) { clone_mat2(spd) }) }),
      )
    }
    Tied => {
      let spd = ensure_spd_matrix(emp, min_covar)
      GmmTiedCov(Array::makei(nc, fn(_) { clone_mat2(spd) }))
    }
  }
}

///|
/// Fit `GMMHMM` by Baum-Welch EM with mixture responsibilities, 2-level K-means++
/// initialization, all 4 covariance types (`Spherical`, `Diag`, `Full`, `Tied`), and
/// selective parameter freezing (`options.params` flags `"s"`, `"t"`, `"w"`, `"m"`, `"c"`).
pub fn GMMHMM::fit(
  self : GMMHMM,
  obs : Array[Array[Double]],
  lengths? : Array[Int32],
  options~ : FitOptions = FitOptions::default(params="stmcw"),
) -> Result[(GMMHMM, FitHistory), HmmError] {
  match self.validate() {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  match validate_fit_options(options) {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  match validate_float_obs(obs, self.n_features) {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  let slices = match split_lengths(obs.length(), lengths) {
    Ok(s) => s
    Err(e) => return Err(e)
  }
  let nc = self.n_components
  let nm = self.n_mix
  let nf = self.n_features
  let rng = Rng::new(options.seed)
  let (init_s, init_t) = init_start_and_trans(
    self.startprob,
    self.transmat,
    options.init_params,
    rng,
  )
  let init_w = if has_param(options.init_params, "w") {
    Array::makei(nc, fn(_) { Array::make(nm, 1.0 / nm.to_double()) })
  } else {
    clone_mat2(self.weights)
  }
  let init_m = if has_param(options.init_params, "m") {
    init_gmm_means(obs, nc, nm, rng)
  } else {
    clone_mat3(self.means)
  }
  let init_c = if has_param(options.init_params, "c") {
    let emp = empirical_covariance(obs, self.min_covar)
    distribute_gmm_covars(emp, self.covariance_type, nc, nm, self.min_covar)
  } else {
    self.covars
  }
  let mut cur : GMMHMM = {
    ..self,
    startprob: init_s,
    transmat: init_t,
    weights: init_w,
    means: init_m,
    covars: init_c,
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
    let post_mix_sum : Array[Array[Double]] = Array::makei(nc, fn(_) {
      Array::make(nm, 0.0)
    })
    let mean_num : Array[Array[Array[Double]]] = Array::makei(nc, fn(_) {
      Array::makei(nm, fn(_) { Array::make(nf, 0.0) })
    })
    // Full frame responsibilities gamma_cm[t][c][m] across all samples
    let gamma_cm : Array[Array[Array[Double]]] = []
    let mut curr_ll = 0.0
    for sl in slices {
      let (s, e) = sl
      let sub = slice_float2d_obs(obs, s, e)
      let sub_len = sub.length()
      // Compute weighted mixture log densities per state once per sequence
      let state_log_wd : Array[Array[Array[Double]]] = []
      let log_em : Array[Array[Double]] = Array::makei(sub_len, fn(_) {
        Array::make(nc, @double.neg_infinity)
      })
      for c in 0..<nc {
        let wd = match cur.compute_log_weighted_densities(sub, c) {
          Ok(v) => v
          Err(err) => return Err(err)
        }
        state_log_wd.push(wd)
        for t in 0..<sub_len {
          log_em[t][c] = logsumexp(wd[t])
        }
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
      for t in 0..<sub_len {
        let frame_cm : Array[Array[Double]] = Array::makei(nc, fn(_) {
          Array::make(nm, 0.0)
        })
        for c in 0..<nc {
          let g_c = post[t][c]
          post_sum[c] += g_c
          let norm_row = log_normalize(state_log_wd[c][t])
          for m in 0..<nm {
            let p_m = if norm_row[m] == @double.neg_infinity {
              0.0
            } else {
              @math.exp(norm_row[m])
            }
            let g_cm = g_c * p_m
            frame_cm[c][m] = g_cm
            post_mix_sum[c][m] += g_cm
            for f in 0..<nf {
              mean_num[c][m][f] += g_cm * sub[t][f]
            }
          }
        }
        gamma_cm.push(frame_cm)
      }
    }
    lls.push(curr_ll)
    iters_done += 1
    // M-step: startprob & transmat
    let (new_s, new_t) = mstep_start_and_trans(
      cur.startprob,
      cur.transmat,
      start_stats,
      trans_stats,
      options,
    )
    // M-step: weights
    let new_w = clone_mat2(cur.weights)
    if has_param(options.params, "w") {
      for c in 0..<nc {
        let row = Array::makei(nm, fn(m) {
          (cur.weights_prior - 1.0 + post_mix_sum[c][m]).max(0.0)
        })
        if normalize_inplace(row) {
          new_w[c] = row
        }
      }
    }
    // M-step: means
    let new_m = clone_mat3(cur.means)
    if has_param(options.params, "m") {
      for c in 0..<nc {
        for m in 0..<nm {
          let denom = post_mix_sum[c][m]
          if denom > 1.0e-12 {
            for f in 0..<nf {
              new_m[c][m][f] = mean_num[c][m][f] / denom
            }
          }
        }
      }
    }
    // M-step: covariances (centered around updated new_m)
    let new_c = if !has_param(options.params, "c") {
      cur.covars
    } else {
      match cur.covariance_type {
        Spherical => {
          let out : Array[Array[Double]] = Array::makei(nc, fn(_) {
            Array::make(nm, cur.min_covar.max(1.0e-6))
          })
          for c in 0..<nc {
            for m in 0..<nm {
              let denom = post_mix_sum[c][m]
              if denom > 1.0e-12 {
                let mut acc = 0.0
                for t in 0..<obs.length() {
                  let g = gamma_cm[t][c][m]
                  for f in 0..<nf {
                    let d = obs[t][f] - new_m[c][m][f]
                    acc += g * d * d
                  }
                }
                out[c][m] = (acc / (nf.to_double() * denom))
                  .max(cur.min_covar)
                  .max(1.0e-9)
              } else {
                match cur.covars {
                  GmmSphericalCov(old) => out[c][m] = old[c][m]
                  GmmDiagCov(_) | GmmFullCov(_) | GmmTiedCov(_) =>
                    return Err(
                      InvalidCovariance(
                        "covariance storage does not match Spherical covariance_type",
                      ),
                    )
                }
              }
            }
          }
          GmmSphericalCov(out)
        }
        Diag => {
          let out : Array[Array[Array[Double]]] = Array::makei(nc, fn(_) {
            Array::makei(nm, fn(_) {
              Array::make(nf, cur.min_covar.max(1.0e-6))
            })
          })
          for c in 0..<nc {
            for m in 0..<nm {
              let denom = post_mix_sum[c][m]
              if denom > 1.0e-12 {
                for f in 0..<nf {
                  let mut acc = 0.0
                  for t in 0..<obs.length() {
                    let d = obs[t][f] - new_m[c][m][f]
                    acc += gamma_cm[t][c][m] * d * d
                  }
                  out[c][m][f] = (acc / denom).max(cur.min_covar).max(1.0e-9)
                }
              } else {
                match cur.covars {
                  GmmDiagCov(old) => out[c][m] = old[c][m].copy()
                  GmmSphericalCov(_) | GmmFullCov(_) | GmmTiedCov(_) =>
                    return Err(
                      InvalidCovariance(
                        "covariance storage does not match Diag covariance_type",
                      ),
                    )
                }
              }
            }
          }
          GmmDiagCov(out)
        }
        Full => {
          let out : Array[Array[Array[Array[Double]]]] = []
          let diff = Array::make(nf, 0.0)
          for c in 0..<nc {
            let state_mats : Array[Array[Array[Double]]] = []
            for m in 0..<nm {
              let denom = post_mix_sum[c][m]
              if denom > 1.0e-12 {
                let mat : Array[Array[Double]] = Array::makei(nf, fn(_) {
                  Array::make(nf, 0.0)
                })
                for t in 0..<obs.length() {
                  let g = gamma_cm[t][c][m]
                  let xt = obs[t]
                  for f in 0..<nf {
                    diff[f] = xt[f] - new_m[c][m][f]
                  }
                  for i in 0..<nf {
                    let gdi = g * diff[i]
                    for j in i..<nf {
                      mat[i][j] += gdi * diff[j]
                    }
                  }
                }
                for i in 0..<nf {
                  for j in i..<nf {
                    let v = mat[i][j] / denom
                    mat[i][j] = v
                    mat[j][i] = v
                  }
                }
                state_mats.push(ensure_spd_matrix(mat, cur.min_covar))
              } else {
                match cur.covars {
                  GmmFullCov(old) => state_mats.push(clone_mat2(old[c][m]))
                  _ =>
                    state_mats.push(
                      ensure_spd_matrix(
                        Array::makei(nf, fn(_) { Array::make(nf, 0.0) }),
                        cur.min_covar,
                      ),
                    )
                }
              }
            }
            out.push(state_mats)
          }
          GmmFullCov(out)
        }
        Tied => {
          let out : Array[Array[Array[Double]]] = []
          let diff = Array::make(nf, 0.0)
          for c in 0..<nc {
            let denom = post_sum[c]
            if denom > 1.0e-12 {
              let mat : Array[Array[Double]] = Array::makei(nf, fn(_) {
                Array::make(nf, 0.0)
              })
              for t in 0..<obs.length() {
                let xt = obs[t]
                for m in 0..<nm {
                  let g = gamma_cm[t][c][m]
                  for f in 0..<nf {
                    diff[f] = xt[f] - new_m[c][m][f]
                  }
                  for i in 0..<nf {
                    let gdi = g * diff[i]
                    for j in i..<nf {
                      mat[i][j] += gdi * diff[j]
                    }
                  }
                }
              }
              for i in 0..<nf {
                for j in i..<nf {
                  let v = mat[i][j] / denom
                  mat[i][j] = v
                  mat[j][i] = v
                }
              }
              out.push(ensure_spd_matrix(mat, cur.min_covar))
            } else {
              match cur.covars {
                GmmTiedCov(old) => out.push(clone_mat2(old[c]))
                _ =>
                  out.push(
                    ensure_spd_matrix(
                      Array::makei(nf, fn(_) { Array::make(nf, 0.0) }),
                      cur.min_covar,
                    ),
                  )
              }
            }
          }
          GmmTiedCov(out)
        }
      }
    }
    cur = {
      ..cur,
      startprob: new_s,
      transmat: new_t,
      weights: new_w,
      means: new_m,
      covars: new_c,
    }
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
/// Fit `GMMHMM` across `n_restarts` deterministic seeds (`options.seed + k`)
/// and return the candidate with the highest finite log-likelihood.
pub fn GMMHMM::fit_best(
  self : GMMHMM,
  obs : Array[Array[Double]],
  lengths? : Array[Int32],
  n_restarts~ : Int32 = 5,
  options~ : FitOptions = FitOptions::default(
    params="stmcw",
    init_params="stmcw",
  ),
) -> Result[(GMMHMM, FitHistory), HmmError] {
  if n_restarts <= 0 {
    return Err(InvalidParameter("n_restarts must be positive"))
  }
  let mut best : (GMMHMM, FitHistory)? = None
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
/// Helper returning the full `(n_features x n_features)` covariance for `(state, mix)`.
fn GMMHMM::component_full_covar(
  self : GMMHMM,
  state : Int32,
  mix : Int32,
) -> Array[Array[Double]] {
  let nf = self.n_features
  match self.covars {
    GmmSphericalCov(mat) => {
      let v = mat[state][mix]
      Array::makei(nf, fn(i) {
        Array::makei(nf, fn(j) { if i == j { v } else { 0.0 } })
      })
    }
    GmmDiagCov(t) =>
      Array::makei(nf, fn(i) {
        Array::makei(nf, fn(j) { if i == j { t[state][mix][i] } else { 0.0 } })
      })
    GmmFullCov(q) => clone_mat2(q[state][mix])
    GmmTiedCov(t) => clone_mat2(t[state])
  }
}

///|
/// Generate synthetic observations and hidden states `(observations, states)` deterministically.
pub fn GMMHMM::sample(
  self : GMMHMM,
  n_samples : Int32,
  seed~ : UInt64 = 42UL,
  initial_state? : Int32,
) -> Result[(Array[Array[Double]], Array[Int32]), HmmError] {
  match self.validate() {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  if n_samples <= 0 {
    return Err(InvalidParameter("n_samples must be positive"))
  }
  let chols : Array[Array[Array[Array[Double]]]] = []
  for c in 0..<self.n_components {
    let state_chols : Array[Array[Array[Double]]] = []
    for m in 0..<self.n_mix {
      match cholesky_lower(self.component_full_covar(c, m)) {
        Ok(l) => state_chols.push(l)
        Err(e) => return Err(e)
      }
    }
    chols.push(state_chols)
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
  let obs : Array[Array[Double]] = []
  let states = Array::make(n_samples, 0)
  for t in 0..<n_samples {
    if t > 0 {
      state = rng.sample_categorical(self.transmat[state])
    }
    states[t] = state
    let mix = rng.sample_categorical(self.weights[state])
    obs.push(rng.sample_mvn(self.means[state][mix], chols[state][mix]))
  }
  Ok((obs, states))
}

///|
/// Akaike Information Criterion for `GMMHMM`.
pub fn GMMHMM::aic(
  self : GMMHMM,
  obs : Array[Array[Double]],
  lengths? : Array[Int32],
) -> Result[Double, HmmError] {
  let ll = match self.score(obs, lengths?) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  Ok(-2.0 * ll + 2.0 * self.n_free_params().to_double())
}

///|
/// Bayesian Information Criterion for `GMMHMM`.
pub fn GMMHMM::bic(
  self : GMMHMM,
  obs : Array[Array[Double]],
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
/// Stationary state occupancy distribution of `GMMHMM`.
pub fn GMMHMM::stationary_distribution(
  self : GMMHMM,
) -> Result[Array[Double], HmmError] {
  match self.validate() {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  compute_stationary_distribution(self.transmat)
}

///|
/// Compute an independent probability-conservation, covariance-SPD, and EM-monotonicity
/// audit certificate for `GMMHMM`.
pub fn GMMHMM::audit(
  self : GMMHMM,
  obs : Array[Array[Double]],
  lengths? : Array[Int32],
  history? : FitHistory,
) -> Result[HmmAuditCertificate, HmmError] {
  match self.validate() {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  let w_err = match
    validate_row_stochastic(
      self.weights,
      self.n_components,
      self.n_mix,
      "weights",
      tol=1.0,
    ) {
    Ok(e) => e
    Err(e) => return Err(e)
  }
  let mut spd_ok = true
  for c in 0..<self.n_components {
    for m in 0..<self.n_mix {
      match cholesky_lower(self.component_full_covar(c, m)) {
        Ok(_) => ()
        Err(_) => spd_ok = false
      }
    }
  }
  let slices = match split_lengths(obs.length(), lengths) {
    Ok(s) => s
    Err(e) => return Err(e)
  }
  let seq_log_ems : Array[Array[Array[Double]]] = []
  for sl in slices {
    let (s, e) = sl
    let sub = slice_float2d_obs(obs, s, e)
    let log_em = match self.compute_log_likelihood(sub) {
      Ok(v) => v
      Err(err) => return Err(err)
    }
    seq_log_ems.push(log_em)
  }
  build_audit_certificate(
    "gmm",
    self.n_components,
    self.n_features,
    self.startprob,
    self.transmat,
    seq_log_ems,
    w_err,
    spd_ok,
    self.n_free_params(),
    history,
  )
}

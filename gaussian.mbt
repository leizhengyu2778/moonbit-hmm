///|
/// Covariance storage variants for `GaussianHMM`, matching all four `hmmlearn` types.
#derive(Debug, Eq, ToJson)
pub(all) enum GaussianCovars {
  /// One isotropic variance scalar per state: shape `(n_components,)`.
  SphericalCov(Array[Double])
  /// Diagonal variances per state: shape `(n_components, n_features)`.
  DiagCov(Array[Array[Double]])
  /// Unrestricted SPD covariance matrix per state: shape `(n_components, n_features, n_features)`.
  FullCov(Array[Array[Array[Double]]])
  /// Shared SPD covariance matrix across all states: shape `(n_features, n_features)`.
  TiedCov(Array[Array[Double]])
}

///|
/// Return the `CovarianceType` tag corresponding to a `GaussianCovars` payload.
pub fn GaussianCovars::cov_type(self : GaussianCovars) -> CovarianceType {
  match self {
    SphericalCov(_) => Spherical
    DiagCov(_) => Diag
    FullCov(_) => Full
    TiedCov(_) => Tied
  }
}

///|
/// Deep-copy a 2D Double matrix.
fn clone_mat2(m : Array[Array[Double]]) -> Array[Array[Double]] {
  Array::makei(m.length(), fn(i) { m[i].copy() })
}

///|
/// Deep-copy a 3D Double tensor.
fn clone_mat3(m : Array[Array[Array[Double]]]) -> Array[Array[Array[Double]]] {
  Array::makei(m.length(), fn(i) { clone_mat2(m[i]) })
}

///|
/// Ensure a symmetric matrix is strictly positive definite by adding diagonal jitter
/// (`min_covar`) if any diagonal entry is below `min_covar` or Cholesky fails.
fn ensure_spd_matrix(
  mat : Array[Array[Double]],
  min_covar : Double,
) -> Array[Array[Double]] {
  let d = mat.length()
  let out = clone_mat2(mat)
  // Symmetrize
  for i in 0..<d {
    for j in (i + 1)..<d {
      let avg = 0.5 * (out[i][j] + out[j][i])
      out[i][j] = avg
      out[j][i] = avg
    }
  }
  let mut needs_floor = false
  for i in 0..<d {
    if out[i][i] < min_covar {
      needs_floor = true
    }
  }
  if !needs_floor {
    // Fast path: return unchanged only when Cholesky confirms strict SPD;
    // otherwise fall through into escalating diagonal jitter regularization.
    if cholesky_lower(out) is Ok(_) {
      return out
    }
  }
  let mut jitter = min_covar.max(1.0e-7)
  for _ in 0..<12 {
    let cand = clone_mat2(out)
    for i in 0..<d {
      cand[i][i] = cand[i][i].max(0.0) + jitter
    }
    if cholesky_lower(cand) is Ok(_) {
      return cand
    }
    jitter *= 10.0
  }
  // Guaranteed strictly positive-definite diagonal fallback if max jitter fails.
  Array::makei(d, fn(i) {
    Array::makei(d, fn(j) {
      if i == j {
        out[i][i].max(min_covar).max(1.0e-6)
      } else {
        0.0
      }
    })
  })
}

///|
/// Hidden Markov Model with multivariate Gaussian emissions supporting all four
/// `hmmlearn` covariance parameterizations (`Spherical`, `Diag`, `Full`, `Tied`).
#derive(Debug, Eq, ToJson)
pub(all) struct GaussianHMM {
  n_components : Int32
  n_features : Int32
  covariance_type : CovarianceType
  startprob : Array[Double]
  transmat : Array[Array[Double]]
  means : Array[Array[Double]]
  covars : GaussianCovars
  /// Floor on covariance diagonals to prevent singular collapse (default `1e-3`).
  min_covar : Double
  /// Normal prior mean for `means` (`0.0` default).
  means_prior : Double
  /// Normal prior precision weight for `means` (`0.0` = MLE).
  means_weight : Double
  /// Diagonal/Wishart prior numerator for `covars` (`0.0` = MLE).
  covars_prior : Double
  /// Prior denominator weight for `covars` (`0.0` = MLE).
  covars_weight : Double
}

///|
/// Construct and strictly validate a `GaussianHMM`.
pub fn GaussianHMM::new(
  startprob : Array[Double],
  transmat : Array[Array[Double]],
  means : Array[Array[Double]],
  covars : GaussianCovars,
  min_covar~ : Double = 1.0e-3,
  means_prior~ : Double = 0.0,
  means_weight~ : Double = 0.0,
  covars_prior~ : Double = 0.0,
  covars_weight~ : Double = 0.0,
) -> Result[GaussianHMM, HmmError] {
  let n_components = startprob.length()
  if n_components <= 0 {
    return Err(InvalidDimension("n_components must be positive"))
  }
  if transmat.length() != n_components {
    return Err(InvalidDimension("transmat row count must equal n_components"))
  }
  if means.length() != n_components {
    return Err(InvalidDimension("means row count must equal n_components"))
  }
  let n_features = means[0].length()
  if n_features <= 0 {
    return Err(InvalidDimension("n_features must be positive"))
  }
  let cov_copy = match covars {
    SphericalCov(v) => SphericalCov(v.copy())
    DiagCov(m) => DiagCov(clone_mat2(m))
    FullCov(t) => FullCov(clone_mat3(t))
    TiedCov(m) => TiedCov(clone_mat2(m))
  }
  let model : GaussianHMM = {
    n_components,
    n_features,
    covariance_type: covars.cov_type(),
    startprob: startprob.copy(),
    transmat: clone_mat2(transmat),
    means: clone_mat2(means),
    covars: cov_copy,
    min_covar,
    means_prior,
    means_weight,
    covars_prior,
    covars_weight,
  }
  match model.validate() {
    Ok(_) => Ok(model)
    Err(e) => Err(e)
  }
}

///|
/// Construct a valid template `GaussianHMM` (useful before `fit` with `init_params="stmc"`).
pub fn GaussianHMM::uniform(
  n_components : Int32,
  n_features : Int32,
  covariance_type~ : CovarianceType = Diag,
  min_covar~ : Double = 1.0e-3,
) -> Result[GaussianHMM, HmmError] {
  if n_components <= 0 || n_features <= 0 {
    return Err(InvalidDimension("n_components and n_features must be positive"))
  }
  let p = 1.0 / n_components.to_double()
  let startprob = Array::make(n_components, p)
  let transmat : Array[Array[Double]] = Array::makei(n_components, fn(_) {
    Array::make(n_components, p)
  })
  let means : Array[Array[Double]] = Array::makei(n_components, fn(c) {
    Array::make(n_features, c.to_double())
  })
  let eye : Array[Array[Double]] = Array::makei(n_features, fn(i) {
    Array::makei(n_features, fn(j) { if i == j { 1.0 } else { 0.0 } })
  })
  let covars = match covariance_type {
    Spherical => SphericalCov(Array::make(n_components, 1.0))
    Diag =>
      DiagCov(
        Array::makei(n_components, fn(_) { Array::make(n_features, 1.0) }),
      )
    Full => FullCov(Array::makei(n_components, fn(_) { clone_mat2(eye) }))
    Tied => TiedCov(eye)
  }
  GaussianHMM::new(startprob, transmat, means, covars, min_covar~)
}

///|
/// Strictly validate dimensions, simplices, means finiteness, and SPD covariances.
pub fn GaussianHMM::validate(self : GaussianHMM) -> Result[Unit, HmmError] {
  if self.n_components <= 0 || self.n_features <= 0 {
    return Err(InvalidDimension("n_components and n_features must be positive"))
  }
  if !is_finite(self.min_covar) || self.min_covar < 0.0 {
    return Err(InvalidParameter("min_covar must be finite and >= 0"))
  }
  if !is_finite(self.means_prior) ||
    !is_finite(self.means_weight) ||
    self.means_weight < 0.0 ||
    !is_finite(self.covars_prior) ||
    self.covars_prior < 0.0 ||
    !is_finite(self.covars_weight) ||
    self.covars_weight < 0.0 {
    return Err(
      InvalidParameter("Gaussian prior parameters must be finite and valid"),
    )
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
  if self.means.length() != self.n_components {
    return Err(InvalidDimension("means row count must equal n_components"))
  }
  for c in 0..<self.n_components {
    if self.means[c].length() != self.n_features {
      return Err(InvalidDimension("means row length must equal n_features"))
    }
    for f in 0..<self.n_features {
      if !is_finite(self.means[c][f]) {
        return Err(InvalidParameter("means contains NaN or infinity"))
      }
    }
  }
  match self.covars {
    SphericalCov(v) => {
      if v.length() != self.n_components {
        return Err(
          InvalidDimension("spherical covars must have length n_components"),
        )
      }
      for c in 0..<self.n_components {
        if !is_finite(v[c]) || v[c] <= 0.0 {
          return Err(
            InvalidCovariance("spherical variance must be finite and > 0"),
          )
        }
      }
    }
    DiagCov(m) => {
      if m.length() != self.n_components {
        return Err(InvalidDimension("diag covars must have n_components rows"))
      }
      for c in 0..<self.n_components {
        if m[c].length() != self.n_features {
          return Err(
            InvalidDimension("diag covars row must have n_features entries"),
          )
        }
        for f in 0..<self.n_features {
          if !is_finite(m[c][f]) || m[c][f] <= 0.0 {
            return Err(
              InvalidCovariance("diag variance must be finite and > 0"),
            )
          }
        }
      }
    }
    FullCov(mats) => {
      if mats.length() != self.n_components {
        return Err(
          InvalidDimension("full covars must have n_components matrices"),
        )
      }
      for c in 0..<self.n_components {
        if mats[c].length() != self.n_features {
          return Err(
            InvalidDimension("full covar matrix size must equal n_features"),
          )
        }
        match cholesky_lower(mats[c]) {
          Err(e) => return Err(e)
          Ok(_) => ()
        }
      }
    }
    TiedCov(mat) => {
      if mat.length() != self.n_features {
        return Err(
          InvalidDimension("tied covar matrix size must equal n_features"),
        )
      }
      match cholesky_lower(mat) {
        Err(e) => return Err(e)
        Ok(_) => ()
      }
    }
  }
  Ok(())
}

///|
/// Return covariances expanded to full `(n_components, n_features, n_features)` tensors,
/// matching `hmmlearn.hmm.GaussianHMM.covars_` property.
pub fn GaussianHMM::full_covars(
  self : GaussianHMM,
) -> Array[Array[Array[Double]]] {
  let nc = self.n_components
  let nf = self.n_features
  match self.covars {
    SphericalCov(v) =>
      Array::makei(nc, fn(c) {
        Array::makei(nf, fn(i) {
          Array::makei(nf, fn(j) { if i == j { v[c] } else { 0.0 } })
        })
      })
    DiagCov(m) =>
      Array::makei(nc, fn(c) {
        Array::makei(nf, fn(i) {
          Array::makei(nf, fn(j) { if i == j { m[c][i] } else { 0.0 } })
        })
      })
    FullCov(mats) => clone_mat3(mats)
    TiedCov(mat) => Array::makei(nc, fn(_) { clone_mat2(mat) })
  }
}

///|
/// Number of free scalar parameters matching `hmmlearn.hmm.GaussianHMM`.
pub fn GaussianHMM::n_free_params(self : GaussianHMM) -> Int32 {
  let nc = self.n_components
  let nf = self.n_features
  let cov_params = match self.covariance_type {
    Spherical => nc
    Diag => nc * nf
    Full => nc * nf * (nf + 1) / 2
    Tied => nf * (nf + 1) / 2
  }
  nc - 1 + nc * (nc - 1) + nc * nf + cov_params
}

///|
fn validate_float_obs(
  obs : Array[Array[Double]],
  n_features : Int32,
) -> Result[Unit, HmmError] {
  if obs.is_empty() {
    return Err(InvalidObservation("observation sequence must be non-empty"))
  }
  for t in 0..<obs.length() {
    if obs[t].length() != n_features {
      return Err(
        InvalidDimension(
          "observation at index " +
          t.to_string() +
          " must have " +
          n_features.to_string() +
          " features, got " +
          obs[t].length().to_string(),
        ),
      )
    }
    for f in 0..<n_features {
      if !is_finite(obs[t][f]) {
        return Err(
          InvalidObservation(
            "observation contains NaN or infinity at index " + t.to_string(),
          ),
        )
      }
    }
  }
  Ok(())
}

///|
fn slice_float2d_obs(
  obs : Array[Array[Double]],
  start : Int32,
  end : Int32,
) -> Array[Array[Double]] {
  Array::makei(end - start, fn(i) { obs[start + i] })
}

///|
/// Compute per-frame log emission likelihood matrix `(T x N)`.
pub fn GaussianHMM::compute_log_likelihood(
  self : GaussianHMM,
  obs : Array[Array[Double]],
) -> Result[Array[Array[Double]], HmmError] {
  match validate_float_obs(obs, self.n_features) {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  match self.covars {
    SphericalCov(v) => log_mvn_density_spherical(obs, self.means, v)
    DiagCov(m) => log_mvn_density_diag(obs, self.means, m)
    FullCov(mats) =>
      log_mvn_density_full(
        obs,
        self.means,
        mats,
        min_covar=self.min_covar.min(1.0e-7),
      )
    TiedCov(mat) =>
      log_mvn_density_tied(
        obs,
        self.means,
        mat,
        min_covar=self.min_covar.min(1.0e-7),
      )
  }
}

///|
/// Compute total log-likelihood `log P(obs | model)`.
pub fn GaussianHMM::score(
  self : GaussianHMM,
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
pub fn GaussianHMM::score_samples(
  self : GaussianHMM,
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
pub fn GaussianHMM::predict_proba(
  self : GaussianHMM,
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
/// future lookahead (suitable for streaming/edge regime estimation).
pub fn GaussianHMM::filter_proba(
  self : GaussianHMM,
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
pub fn GaussianHMM::decode(
  self : GaussianHMM,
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
pub fn GaussianHMM::predict(
  self : GaussianHMM,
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
/// Distribute an empirical `(D x D)` covariance matrix into the requested `CovarianceType`.
fn distribute_gaussian_covars(
  emp_cov : Array[Array[Double]],
  cov_type : CovarianceType,
  n_components : Int32,
  min_covar : Double,
) -> GaussianCovars {
  let nf = emp_cov.length()
  match cov_type {
    Spherical => {
      let mut trace = 0.0
      for i in 0..<nf {
        trace += emp_cov[i][i]
      }
      let v = (trace / nf.to_double()).max(min_covar).max(1.0e-6)
      SphericalCov(Array::make(n_components, v))
    }
    Diag => {
      let diag = Array::makei(nf, fn(i) {
        emp_cov[i][i].max(min_covar).max(1.0e-6)
      })
      DiagCov(Array::makei(n_components, fn(_) { diag.copy() }))
    }
    Full => {
      let spd = ensure_spd_matrix(emp_cov, min_covar)
      FullCov(Array::makei(n_components, fn(_) { clone_mat2(spd) }))
    }
    Tied => TiedCov(ensure_spd_matrix(emp_cov, min_covar))
  }
}

///|
/// Fit `GaussianHMM` by Baum-Welch EM with K-means++ initialization, all 4 covariance
/// types (`Spherical`, `Diag`, `Full`, `Tied`), `min_covar` regularization, and selective
/// parameter freezing (`options.params` flags `"s"`, `"t"`, `"m"`, `"c"`).
pub fn GaussianHMM::fit(
  self : GaussianHMM,
  obs : Array[Array[Double]],
  lengths? : Array[Int32],
  options~ : FitOptions = FitOptions::default(params="stmc"),
) -> Result[(GaussianHMM, FitHistory), HmmError] {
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
  let nf = self.n_features
  let rng = Rng::new(options.seed)
  let (init_s, init_t) = init_start_and_trans(
    self.startprob,
    self.transmat,
    options.init_params,
    rng,
  )
  let init_m = if has_param(options.init_params, "m") {
    kmeans_pp(obs, nc, rng)
  } else {
    clone_mat2(self.means)
  }
  let init_c = if has_param(options.init_params, "c") {
    let emp = empirical_covariance(obs, self.min_covar)
    distribute_gaussian_covars(emp, self.covariance_type, nc, self.min_covar)
  } else {
    self.covars
  }
  let mut cur : GaussianHMM = {
    ..self,
    startprob: init_s,
    transmat: init_t,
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
    let obs_sum : Array[Array[Double]] = Array::makei(nc, fn(_) {
      Array::make(nf, 0.0)
    })
    let all_posts : Array[Array[Double]] = []
    let mut curr_ll = 0.0
    for sl in slices {
      let (s, e) = sl
      let sub = slice_float2d_obs(obs, s, e)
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
        all_posts.push(post[t])
        for c in 0..<nc {
          let g = post[t][c]
          post_sum[c] += g
          for f in 0..<nf {
            obs_sum[c][f] += g * sub[t][f]
          }
        }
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
    // M-step: means
    let new_m = clone_mat2(cur.means)
    if has_param(options.params, "m") {
      for c in 0..<nc {
        let denom = cur.means_weight + post_sum[c]
        if denom > 1.0e-15 {
          for f in 0..<nf {
            new_m[c][f] = (cur.means_weight * cur.means_prior + obs_sum[c][f]) /
              denom
          }
        }
      }
    }
    // M-step: covariances (centered around new_m for zero catastrophic cancellation)
    let new_c = if !has_param(options.params, "c") {
      cur.covars
    } else {
      match cur.covariance_type {
        Spherical => {
          let out = Array::make(nc, 0.0)
          let c_w_eff = (cur.covars_weight - 1.0).max(0.0)
          for c in 0..<nc {
            let denom = (c_w_eff + post_sum[c]).max(1.0e-5)
            let mut sum_var = 0.0
            for f in 0..<nf {
              let mut c_n = cur.means_weight *
                (new_m[c][f] - cur.means_prior) *
                (new_m[c][f] - cur.means_prior)
              for t in 0..<obs.length() {
                let d = obs[t][f] - new_m[c][f]
                c_n += all_posts[t][c] * d * d
              }
              sum_var += (cur.covars_prior + c_n) / denom
            }
            out[c] = (sum_var / nf.to_double()).max(cur.min_covar).max(1.0e-9)
          }
          SphericalCov(out)
        }
        Diag => {
          let out : Array[Array[Double]] = Array::makei(nc, fn(_) {
            Array::make(nf, 0.0)
          })
          let c_w_eff = (cur.covars_weight - 1.0).max(0.0)
          for c in 0..<nc {
            let denom = (c_w_eff + post_sum[c]).max(1.0e-5)
            for f in 0..<nf {
              let md = new_m[c][f] - cur.means_prior
              let mut c_n = cur.means_weight * md * md
              for t in 0..<obs.length() {
                let d = obs[t][f] - new_m[c][f]
                c_n += all_posts[t][c] * d * d
              }
              out[c][f] = ((cur.covars_prior + c_n) / denom)
                .max(cur.min_covar)
                .max(1.0e-9)
            }
          }
          DiagCov(out)
        }
        Full => {
          let cvweight = (cur.covars_weight - nf.to_double()).max(0.0)
          let mats : Array[Array[Array[Double]]] = []
          let diff = Array::make(nf, 0.0)
          for c in 0..<nc {
            let denom = (cvweight + post_sum[c]).max(1.0e-5)
            let mat : Array[Array[Double]] = Array::makei(nf, fn(_) {
              Array::make(nf, 0.0)
            })
            for i in 0..<nf {
              let mdi = new_m[c][i] - cur.means_prior
              for j in i..<nf {
                let mdj = new_m[c][j] - cur.means_prior
                let prior_term = if i == j { cur.covars_prior } else { 0.0 }
                mat[i][j] = prior_term + cur.means_weight * mdi * mdj
              }
            }
            for t in 0..<obs.length() {
              let g = all_posts[t][c]
              let xt = obs[t]
              for f in 0..<nf {
                diff[f] = xt[f] - new_m[c][f]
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
            mats.push(ensure_spd_matrix(mat, cur.min_covar))
          }
          FullCov(mats)
        }
        Tied => {
          let cvweight = (cur.covars_weight - nf.to_double()).max(0.0)
          let mut total_post = 0.0
          for p in post_sum {
            total_post += p
          }
          let denom = (cvweight + total_post).max(1.0e-5)
          let mat : Array[Array[Double]] = Array::makei(nf, fn(_) {
            Array::make(nf, 0.0)
          })
          let diff = Array::make(nf, 0.0)
          for i in 0..<nf {
            mat[i][i] = cur.covars_prior
          }
          for c in 0..<nc {
            for i in 0..<nf {
              let mdi = new_m[c][i] - cur.means_prior
              for j in i..<nf {
                let mdj = new_m[c][j] - cur.means_prior
                mat[i][j] += cur.means_weight * mdi * mdj
              }
            }
            for t in 0..<obs.length() {
              let g = all_posts[t][c]
              let xt = obs[t]
              for f in 0..<nf {
                diff[f] = xt[f] - new_m[c][f]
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
          TiedCov(ensure_spd_matrix(mat, cur.min_covar))
        }
      }
    }
    cur = {
      ..cur,
      startprob: new_s,
      transmat: new_t,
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
/// Fit `GaussianHMM` across `n_restarts` deterministic seeds (`options.seed + k`)
/// and return the candidate with the highest finite log-likelihood.
pub fn GaussianHMM::fit_best(
  self : GaussianHMM,
  obs : Array[Array[Double]],
  lengths? : Array[Int32],
  n_restarts~ : Int32 = 5,
  options~ : FitOptions = FitOptions::default(params="stmc", init_params="stmc"),
) -> Result[(GaussianHMM, FitHistory), HmmError] {
  if n_restarts <= 0 {
    return Err(InvalidParameter("n_restarts must be positive"))
  }
  let mut best : (GaussianHMM, FitHistory)? = None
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
/// Generate synthetic continuous observations and state sequence `(observations, states)`
/// deterministically using SplitMix64 + Box-Muller + Cholesky factors.
pub fn GaussianHMM::sample(
  self : GaussianHMM,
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
  let full = self.full_covars()
  let chols : Array[Array[Array[Double]]] = []
  for c in 0..<self.n_components {
    match cholesky_lower(full[c]) {
      Ok(l) => chols.push(l)
      Err(e) => return Err(e)
    }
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
    obs.push(rng.sample_mvn(self.means[state], chols[state]))
  }
  Ok((obs, states))
}

///|
/// Akaike Information Criterion for `GaussianHMM`.
pub fn GaussianHMM::aic(
  self : GaussianHMM,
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
/// Bayesian Information Criterion for `GaussianHMM`.
pub fn GaussianHMM::bic(
  self : GaussianHMM,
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
/// Stationary state occupancy distribution of `GaussianHMM`.
pub fn GaussianHMM::stationary_distribution(
  self : GaussianHMM,
) -> Result[Array[Double], HmmError] {
  match self.validate() {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  compute_stationary_distribution(self.transmat)
}

///|
/// Compute an independent probability-conservation, covariance-SPD, and EM-monotonicity
/// audit certificate for `GaussianHMM`.
pub fn GaussianHMM::audit(
  self : GaussianHMM,
  obs : Array[Array[Double]],
  lengths? : Array[Int32],
  history? : FitHistory,
) -> Result[HmmAuditCertificate, HmmError] {
  match self.validate() {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  let mut spd_ok = true
  let full = self.full_covars()
  for c in 0..<self.n_components {
    match cholesky_lower(full[c]) {
      Ok(_) => ()
      Err(_) => spd_ok = false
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
    "gaussian",
    self.n_components,
    self.n_features,
    self.startprob,
    self.transmat,
    seq_log_ems,
    0.0,
    spd_ok,
    self.n_free_params(),
    history,
  )
}

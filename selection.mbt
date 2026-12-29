///|
fn validate_selection_range(
  min_components : Int32,
  max_components : Int32,
  n_restarts : Int32,
) -> Result[Unit, HmmError] {
  if min_components <= 0 {
    return Err(InvalidParameter("min_components must be positive"))
  }
  if max_components < min_components {
    return Err(InvalidParameter("max_components must be >= min_components"))
  }
  if n_restarts <= 0 {
    return Err(InvalidParameter("n_restarts must be positive"))
  }
  Ok(())
}

///|
fn candidate_score(
  c : ModelSelectionCandidate,
  criterion : ModelSelectionCriterion,
) -> Double {
  match criterion {
    Aic => c.aic
    Bic => c.bic
  }
}

///|
fn is_better_candidate(
  cand : ModelSelectionCandidate,
  best : ModelSelectionCandidate,
  criterion : ModelSelectionCriterion,
) -> Bool {
  if cand.certified && !best.certified {
    return true
  }
  if !cand.certified && best.certified {
    return false
  }
  let cs = candidate_score(cand, criterion)
  let bs = candidate_score(best, criterion)
  is_finite(cs) && (!is_finite(bs) || cs < bs)
}

///|
/// Sweep `n_components` in `[min_components, max_components]` for `CategoricalHMM`
/// using deterministic multi-restart Baum-Welch EM (`fit_best`) and select the
/// audit-certified model minimizing AIC or BIC.
pub fn select_best_categorical(
  obs : Array[Int32],
  n_features : Int32,
  min_components~ : Int32 = 1,
  max_components~ : Int32 = 4,
  criterion~ : ModelSelectionCriterion = Bic,
  lengths? : Array[Int32],
  n_restarts~ : Int32 = 4,
  emissionprob_prior~ : Double = 1.0,
  min_prob~ : Double = 1.0e-6,
  options~ : FitOptions = FitOptions::default(
    n_iter=60,
    tol=1.0e-5,
    params="ste",
    init_params="ste",
  ),
) -> Result[(CategoricalHMM, FitHistory, ModelSelectionReport), HmmError] {
  match validate_selection_range(min_components, max_components, n_restarts) {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  if n_features <= 0 {
    return Err(InvalidDimension("n_features must be positive"))
  }
  let candidates : Array[ModelSelectionCandidate] = []
  let mut best_model : CategoricalHMM? = None
  let mut best_hist : FitHistory? = None
  let mut best_cand : ModelSelectionCandidate? = None
  for nc in min_components..<=max_components {
    let tpl = match
      CategoricalHMM::uniform(nc, n_features, emissionprob_prior~, min_prob~) {
      Ok(m) => m
      Err(e) => return Err(e)
    }
    let run_opts : FitOptions = {
      ..options,
      seed: options.seed + (nc * 1009).to_uint64(),
    }
    let (fitted, hist) = match
      tpl.fit_best(obs, lengths?, n_restarts~, options=run_opts) {
      Ok(pair) => pair
      Err(e) => return Err(e)
    }
    let cert = match fitted.audit(obs, lengths?, history=hist) {
      Ok(c) => c
      Err(e) => return Err(e)
    }
    let cand : ModelSelectionCandidate = {
      n_components: nc,
      n_free_params: fitted.n_free_params(),
      log_likelihood: cert.log_likelihood,
      aic: cert.aic,
      bic: cert.bic,
      iterations: hist.iterations,
      converged: hist.converged,
      certified: cert.certified,
    }
    candidates.push(cand)
    let replace = match best_cand {
      None => true
      Some(prev) => is_better_candidate(cand, prev, criterion)
    }
    if replace {
      best_model = Some(fitted)
      best_hist = Some(hist)
      best_cand = Some(cand)
    }
  }
  match (best_model, best_hist, best_cand) {
    (Some(m), Some(h), Some(bc)) =>
      Ok(
        (
          m,
          h,
          {
            model_kind: "categorical",
            criterion,
            best_n_components: bc.n_components,
            candidates,
          },
        ),
      )
    _ => Err(InvalidParameter("no candidate models evaluated"))
  }
}

///|
/// Sweep `n_components` in `[min_components, max_components]` for `GaussianHMM`
/// using deterministic multi-restart Baum-Welch EM (`fit_best`) and select the
/// audit-certified model minimizing AIC or BIC.
pub fn select_best_gaussian(
  obs : Array[Array[Double]],
  covariance_type~ : CovarianceType = Full,
  min_components~ : Int32 = 1,
  max_components~ : Int32 = 4,
  criterion~ : ModelSelectionCriterion = Bic,
  lengths? : Array[Int32],
  n_restarts~ : Int32 = 4,
  min_covar~ : Double = 1.0e-3,
  options~ : FitOptions = FitOptions::default(
    n_iter=60,
    tol=1.0e-5,
    params="stmc",
    init_params="stmc",
  ),
) -> Result[(GaussianHMM, FitHistory, ModelSelectionReport), HmmError] {
  match validate_selection_range(min_components, max_components, n_restarts) {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  if obs.is_empty() || obs[0].is_empty() {
    return Err(
      InvalidObservation(
        "observation sequence and feature dimension must be non-empty",
      ),
    )
  }
  let n_features = obs[0].length()
  let candidates : Array[ModelSelectionCandidate] = []
  let mut best_model : GaussianHMM? = None
  let mut best_hist : FitHistory? = None
  let mut best_cand : ModelSelectionCandidate? = None
  for nc in min_components..<=max_components {
    let tpl = match
      GaussianHMM::uniform(nc, n_features, covariance_type~, min_covar~) {
      Ok(m) => m
      Err(e) => return Err(e)
    }
    let run_opts : FitOptions = {
      ..options,
      seed: options.seed + (nc * 1009).to_uint64(),
    }
    let (fitted, hist) = match
      tpl.fit_best(obs, lengths?, n_restarts~, options=run_opts) {
      Ok(pair) => pair
      Err(e) => return Err(e)
    }
    let cert = match fitted.audit(obs, lengths?, history=hist) {
      Ok(c) => c
      Err(e) => return Err(e)
    }
    let cand : ModelSelectionCandidate = {
      n_components: nc,
      n_free_params: fitted.n_free_params(),
      log_likelihood: cert.log_likelihood,
      aic: cert.aic,
      bic: cert.bic,
      iterations: hist.iterations,
      converged: hist.converged,
      certified: cert.certified,
    }
    candidates.push(cand)
    let replace = match best_cand {
      None => true
      Some(prev) => is_better_candidate(cand, prev, criterion)
    }
    if replace {
      best_model = Some(fitted)
      best_hist = Some(hist)
      best_cand = Some(cand)
    }
  }
  match (best_model, best_hist, best_cand) {
    (Some(m), Some(h), Some(bc)) =>
      Ok(
        (
          m,
          h,
          {
            model_kind: "gaussian",
            criterion,
            best_n_components: bc.n_components,
            candidates,
          },
        ),
      )
    _ => Err(InvalidParameter("no candidate models evaluated"))
  }
}

///|
/// Sweep `n_components` in `[min_components, max_components]` for `PoissonHMM`
/// using deterministic multi-restart Baum-Welch EM (`fit_best`) and select the
/// audit-certified model minimizing AIC or BIC.
pub fn select_best_poisson(
  obs : Array[Array[Int32]],
  min_components~ : Int32 = 1,
  max_components~ : Int32 = 4,
  criterion~ : ModelSelectionCriterion = Bic,
  lengths? : Array[Int32],
  n_restarts~ : Int32 = 4,
  lambdas_prior~ : Double = 0.0,
  lambdas_weight~ : Double = 0.0,
  min_lambda~ : Double = 1.0e-6,
  options~ : FitOptions = FitOptions::default(
    n_iter=60,
    tol=1.0e-5,
    params="stl",
    init_params="stl",
  ),
) -> Result[(PoissonHMM, FitHistory, ModelSelectionReport), HmmError] {
  match validate_selection_range(min_components, max_components, n_restarts) {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  if obs.is_empty() || obs[0].is_empty() {
    return Err(
      InvalidObservation(
        "observation sequence and feature dimension must be non-empty",
      ),
    )
  }
  let n_features = obs[0].length()
  let candidates : Array[ModelSelectionCandidate] = []
  let mut best_model : PoissonHMM? = None
  let mut best_hist : FitHistory? = None
  let mut best_cand : ModelSelectionCandidate? = None
  for nc in min_components..<=max_components {
    let tpl = match
      PoissonHMM::uniform(
        nc,
        n_features,
        lambdas_prior~,
        lambdas_weight~,
        min_lambda~,
      ) {
      Ok(m) => m
      Err(e) => return Err(e)
    }
    let run_opts : FitOptions = {
      ..options,
      seed: options.seed + (nc * 1009).to_uint64(),
    }
    let (fitted, hist) = match
      tpl.fit_best(obs, lengths?, n_restarts~, options=run_opts) {
      Ok(pair) => pair
      Err(e) => return Err(e)
    }
    let cert = match fitted.audit(obs, lengths?, history=hist) {
      Ok(c) => c
      Err(e) => return Err(e)
    }
    let cand : ModelSelectionCandidate = {
      n_components: nc,
      n_free_params: fitted.n_free_params(),
      log_likelihood: cert.log_likelihood,
      aic: cert.aic,
      bic: cert.bic,
      iterations: hist.iterations,
      converged: hist.converged,
      certified: cert.certified,
    }
    candidates.push(cand)
    let replace = match best_cand {
      None => true
      Some(prev) => is_better_candidate(cand, prev, criterion)
    }
    if replace {
      best_model = Some(fitted)
      best_hist = Some(hist)
      best_cand = Some(cand)
    }
  }
  match (best_model, best_hist, best_cand) {
    (Some(m), Some(h), Some(bc)) =>
      Ok(
        (
          m,
          h,
          {
            model_kind: "poisson",
            criterion,
            best_n_components: bc.n_components,
            candidates,
          },
        ),
      )
    _ => Err(InvalidParameter("no candidate models evaluated"))
  }
}

///|
/// Sweep `n_components` in `[min_components, max_components]` for `GMMHMM`
/// using deterministic multi-restart Baum-Welch EM (`fit_best`) and select the
/// audit-certified model minimizing AIC or BIC.
pub fn select_best_gmm(
  obs : Array[Array[Double]],
  n_mix~ : Int32 = 2,
  covariance_type~ : CovarianceType = Full,
  min_components~ : Int32 = 1,
  max_components~ : Int32 = 3,
  criterion~ : ModelSelectionCriterion = Bic,
  lengths? : Array[Int32],
  n_restarts~ : Int32 = 3,
  min_covar~ : Double = 1.0e-3,
  weights_prior~ : Double = 1.0,
  options~ : FitOptions = FitOptions::default(
    n_iter=40,
    tol=1.0e-5,
    params="stmcw",
    init_params="stmcw",
  ),
) -> Result[(GMMHMM, FitHistory, ModelSelectionReport), HmmError] {
  match validate_selection_range(min_components, max_components, n_restarts) {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  if n_mix <= 0 {
    return Err(InvalidDimension("n_mix must be positive"))
  }
  if obs.is_empty() || obs[0].is_empty() {
    return Err(
      InvalidObservation(
        "observation sequence and feature dimension must be non-empty",
      ),
    )
  }
  let n_features = obs[0].length()
  let candidates : Array[ModelSelectionCandidate] = []
  let mut best_model : GMMHMM? = None
  let mut best_hist : FitHistory? = None
  let mut best_cand : ModelSelectionCandidate? = None
  for nc in min_components..<=max_components {
    let tpl = match
      GMMHMM::uniform(
        nc,
        n_mix,
        n_features,
        covariance_type~,
        min_covar~,
        weights_prior~,
      ) {
      Ok(m) => m
      Err(e) => return Err(e)
    }
    let run_opts : FitOptions = {
      ..options,
      seed: options.seed + (nc * 1009).to_uint64(),
    }
    let (fitted, hist) = match
      tpl.fit_best(obs, lengths?, n_restarts~, options=run_opts) {
      Ok(pair) => pair
      Err(e) => return Err(e)
    }
    let cert = match fitted.audit(obs, lengths?, history=hist) {
      Ok(c) => c
      Err(e) => return Err(e)
    }
    let cand : ModelSelectionCandidate = {
      n_components: nc,
      n_free_params: fitted.n_free_params(),
      log_likelihood: cert.log_likelihood,
      aic: cert.aic,
      bic: cert.bic,
      iterations: hist.iterations,
      converged: hist.converged,
      certified: cert.certified,
    }
    candidates.push(cand)
    let replace = match best_cand {
      None => true
      Some(prev) => is_better_candidate(cand, prev, criterion)
    }
    if replace {
      best_model = Some(fitted)
      best_hist = Some(hist)
      best_cand = Some(cand)
    }
  }
  match (best_model, best_hist, best_cand) {
    (Some(m), Some(h), Some(bc)) =>
      Ok(
        (
          m,
          h,
          {
            model_kind: "gmm",
            criterion,
            best_n_components: bc.n_components,
            candidates,
          },
        ),
      )
    _ => Err(InvalidParameter("no candidate models evaluated"))
  }
}

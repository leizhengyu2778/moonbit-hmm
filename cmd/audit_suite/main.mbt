///|
priv suberror RunError {
  RunError(String)
}

///|
fn[T] ok_or_raise(res : Result[T, @hmm.HmmError]) -> T raise RunError {
  match res {
    Ok(v) => v
    Err(e) => raise RunError(ToJson::to_json(e).stringify())
  }
}

///|
/// Emit comprehensive deterministic inference, Baum-Welch EM, and probability-conservation
/// audit JSON across all four HMM families and all four Gaussian covariance types.
/// Consumed directly by `verification/verify_oracle.py` for independent NumPy/SciPy and
/// upstream `hmmlearn` cross-verification across JS, Wasm-GC, and Native backends.
fn run() -> Unit raise RunError {
  // 1. CategoricalHMM (fixed parameters & multi-sequence batch for exact oracle matching)
  let cat_model = ok_or_raise(
    @hmm.CategoricalHMM::new([0.6, 0.4], [[0.75, 0.25], [0.20, 0.80]], [
      [0.60, 0.25, 0.15],
      [0.10, 0.30, 0.60],
    ]),
  )
  let cat_obs : Array[Int32] = [
    0, 0, 1, 0, 2, 2, 2, 1, 2, 0, 0, 0, 1, 2, 2, 1, 0, 0, 2, 2, 2, 2, 1, 0,
  ]
  let cat_lengths : Array[Int32] = [14, 10]
  let cat_ss = ok_or_raise(
    cat_model.score_samples(cat_obs, lengths=cat_lengths),
  )
  let cat_filt = ok_or_raise(
    cat_model.filter_proba(cat_obs, lengths=cat_lengths),
  )
  let cat_vit = ok_or_raise(
    cat_model.decode(cat_obs, lengths=cat_lengths, algorithm=@hmm.Viterbi),
  )
  let cat_map = ok_or_raise(
    cat_model.decode(cat_obs, lengths=cat_lengths, algorithm=@hmm.Map),
  )
  let cat_pi = ok_or_raise(cat_model.stationary_distribution())
  let (cat_em5, cat_hist5) = ok_or_raise(
    cat_model.fit(
      cat_obs,
      lengths=cat_lengths,
      options=@hmm.FitOptions::default(
        n_iter=5,
        tol=0.0,
        params="ste",
        init_params="",
      ),
    ),
  )
  let cat_cert = ok_or_raise(
    cat_em5.audit(cat_obs, lengths=cat_lengths, history=cat_hist5),
  )
  let cat_aic = ok_or_raise(cat_model.aic(cat_obs, lengths=cat_lengths))
  let cat_bic = ok_or_raise(cat_model.bic(cat_obs, lengths=cat_lengths))

  // 2. GaussianHMM across all 4 covariance types (Spherical, Diag, Full, Tied)
  let g_obs : Array[Array[Double]] = [
    [1.1, 0.4],
    [1.4, 0.9],
    [0.8, 0.2],
    [1.2, 0.7],
    [-1.5, -0.8],
    [-2.0, -1.2],
    [-1.7, -0.5],
    [-2.2, -1.4],
    [0.9, 0.5],
    [1.5, 1.0],
    [-1.8, -1.1],
    [-1.4, -0.9],
    [1.0, 0.3],
    [1.3, 0.6],
    [-1.9, -1.3],
    [-2.1, -1.0],
  ]
  let g_lengths : Array[Int32] = [10, 6]
  let g_start = [0.55, 0.45]
  let g_trans = [[0.82, 0.18], [0.22, 0.78]]
  let g_means = [[1.0, 0.5], [-1.8, -1.0]]

  let g_full = ok_or_raise(
    @hmm.GaussianHMM::new(
      g_start,
      g_trans,
      g_means,
      @hmm.FullCov([
        [[0.50, 0.15], [0.15, 0.40]],
        [[0.60, -0.10], [-0.10, 0.45]],
      ]),
      min_covar=1.0e-6,
    ),
  )
  let gf_ss = ok_or_raise(g_full.score_samples(g_obs, lengths=g_lengths))
  let gf_filt = ok_or_raise(g_full.filter_proba(g_obs, lengths=g_lengths))
  let gf_vit = ok_or_raise(g_full.decode(g_obs, lengths=g_lengths))
  let (gf_em5, gf_hist5) = ok_or_raise(
    g_full.fit(
      g_obs,
      lengths=g_lengths,
      options=@hmm.FitOptions::default(
        n_iter=5,
        tol=0.0,
        params="stmc",
        init_params="",
      ),
    ),
  )
  let gf_cert = ok_or_raise(
    gf_em5.audit(g_obs, lengths=g_lengths, history=gf_hist5),
  )
  let gf_aic = ok_or_raise(g_full.aic(g_obs, lengths=g_lengths))
  let gf_bic = ok_or_raise(g_full.bic(g_obs, lengths=g_lengths))

  let g_diag = ok_or_raise(
    @hmm.GaussianHMM::new(
      g_start,
      g_trans,
      g_means,
      @hmm.DiagCov([[0.50, 0.40], [0.60, 0.45]]),
      min_covar=1.0e-6,
    ),
  )
  let gd_ss = ok_or_raise(g_diag.score_samples(g_obs, lengths=g_lengths))
  let gd_filt = ok_or_raise(g_diag.filter_proba(g_obs, lengths=g_lengths))
  let gd_vit = ok_or_raise(g_diag.decode(g_obs, lengths=g_lengths))
  let (gd_em5, gd_hist5) = ok_or_raise(
    g_diag.fit(
      g_obs,
      lengths=g_lengths,
      options=@hmm.FitOptions::default(
        n_iter=5,
        tol=0.0,
        params="stmc",
        init_params="",
      ),
    ),
  )
  let gd_cert = ok_or_raise(
    gd_em5.audit(g_obs, lengths=g_lengths, history=gd_hist5),
  )
  let gd_aic = ok_or_raise(g_diag.aic(g_obs, lengths=g_lengths))
  let gd_bic = ok_or_raise(g_diag.bic(g_obs, lengths=g_lengths))

  let g_sph = ok_or_raise(
    @hmm.GaussianHMM::new(
      g_start,
      g_trans,
      g_means,
      @hmm.SphericalCov([0.45, 0.55]),
      min_covar=1.0e-6,
    ),
  )
  let gs_ss = ok_or_raise(g_sph.score_samples(g_obs, lengths=g_lengths))
  let gs_filt = ok_or_raise(g_sph.filter_proba(g_obs, lengths=g_lengths))
  let gs_vit = ok_or_raise(g_sph.decode(g_obs, lengths=g_lengths))
  let (gs_em5, gs_hist5) = ok_or_raise(
    g_sph.fit(
      g_obs,
      lengths=g_lengths,
      options=@hmm.FitOptions::default(
        n_iter=5,
        tol=0.0,
        params="stmc",
        init_params="",
      ),
    ),
  )
  let gs_cert = ok_or_raise(
    gs_em5.audit(g_obs, lengths=g_lengths, history=gs_hist5),
  )
  let gs_aic = ok_or_raise(g_sph.aic(g_obs, lengths=g_lengths))
  let gs_bic = ok_or_raise(g_sph.bic(g_obs, lengths=g_lengths))

  let g_tied = ok_or_raise(
    @hmm.GaussianHMM::new(
      g_start,
      g_trans,
      g_means,
      @hmm.TiedCov([[0.55, 0.08], [0.08, 0.42]]),
      min_covar=1.0e-6,
    ),
  )
  let gt_ss = ok_or_raise(g_tied.score_samples(g_obs, lengths=g_lengths))
  let gt_filt = ok_or_raise(g_tied.filter_proba(g_obs, lengths=g_lengths))
  let gt_vit = ok_or_raise(g_tied.decode(g_obs, lengths=g_lengths))
  let (gt_em5, gt_hist5) = ok_or_raise(
    g_tied.fit(
      g_obs,
      lengths=g_lengths,
      options=@hmm.FitOptions::default(
        n_iter=5,
        tol=0.0,
        params="stmc",
        init_params="",
      ),
    ),
  )
  let gt_cert = ok_or_raise(
    gt_em5.audit(g_obs, lengths=g_lengths, history=gt_hist5),
  )
  let gt_aic = ok_or_raise(g_tied.aic(g_obs, lengths=g_lengths))
  let gt_bic = ok_or_raise(g_tied.bic(g_obs, lengths=g_lengths))

  // 3. PoissonHMM (2D counts incl. large counts k > 20 exercising Lanczos lgamma)
  let p_model = ok_or_raise(
    @hmm.PoissonHMM::new([0.5, 0.5], [[0.85, 0.15], [0.20, 0.80]], [
      [2.5, 1.2],
      [18.0, 26.0],
    ]),
  )
  let p_obs : Array[Array[Int32]] = [
    [2, 1],
    [3, 0],
    [1, 2],
    [4, 1],
    [16, 25],
    [21, 30],
    [19, 24],
    [22, 28],
    [2, 1],
    [0, 2],
    [17, 27],
    [20, 23],
  ]
  let p_ss = ok_or_raise(p_model.score_samples(p_obs))
  let p_filt = ok_or_raise(p_model.filter_proba(p_obs))
  let p_vit = ok_or_raise(p_model.decode(p_obs))
  let (p_em5, p_hist5) = ok_or_raise(
    p_model.fit(
      p_obs,
      options=@hmm.FitOptions::default(
        n_iter=5,
        tol=0.0,
        params="stl",
        init_params="",
      ),
    ),
  )
  let p_cert = ok_or_raise(p_em5.audit(p_obs, history=p_hist5))
  let p_aic = ok_or_raise(p_model.aic(p_obs))
  let p_bic = ok_or_raise(p_model.bic(p_obs))

  // 4. GMMHMM across ALL 4 covariance types (Full, Diag, Spherical, Tied)
  let gmm_full = ok_or_raise(
    @hmm.GMMHMM::new(
      [0.55, 0.45],
      [[0.85, 0.15], [0.18, 0.82]],
      [[0.6, 0.4], [0.35, 0.65]],
      [[[0.8, 0.3], [1.6, 1.1]], [[-1.5, -0.7], [-2.3, -1.4]]],
      @hmm.GmmFullCov([
        [[[0.45, 0.10], [0.10, 0.35]], [[0.40, -0.05], [-0.05, 0.38]]],
        [[[0.50, 0.08], [0.08, 0.42]], [[0.48, -0.06], [-0.06, 0.45]]],
      ]),
      min_covar=1.0e-6,
    ),
  )
  let gmmf_ss = ok_or_raise(gmm_full.score_samples(g_obs, lengths=g_lengths))
  let gmmf_filt = ok_or_raise(gmm_full.filter_proba(g_obs, lengths=g_lengths))
  let gmmf_vit = ok_or_raise(gmm_full.decode(g_obs, lengths=g_lengths))
  let (gmmf_em5, gmmf_hist5) = ok_or_raise(
    gmm_full.fit(
      g_obs,
      lengths=g_lengths,
      options=@hmm.FitOptions::default(
        n_iter=5,
        tol=0.0,
        params="stmcw",
        init_params="",
      ),
    ),
  )
  let gmmf_cert = ok_or_raise(
    gmmf_em5.audit(g_obs, lengths=g_lengths, history=gmmf_hist5),
  )

  let gmm_diag = ok_or_raise(
    @hmm.GMMHMM::new(
      [0.55, 0.45],
      [[0.85, 0.15], [0.18, 0.82]],
      [[0.6, 0.4], [0.35, 0.65]],
      [[[0.8, 0.3], [1.6, 1.1]], [[-1.5, -0.7], [-2.3, -1.4]]],
      @hmm.GmmDiagCov([
        [[0.45, 0.35], [0.40, 0.38]],
        [[0.50, 0.42], [0.48, 0.45]],
      ]),
      min_covar=1.0e-6,
    ),
  )
  let gmmd_ss = ok_or_raise(gmm_diag.score_samples(g_obs, lengths=g_lengths))
  let gmmd_filt = ok_or_raise(gmm_diag.filter_proba(g_obs, lengths=g_lengths))
  let gmmd_vit = ok_or_raise(gmm_diag.decode(g_obs, lengths=g_lengths))
  let (gmmd_em5, gmmd_hist5) = ok_or_raise(
    gmm_diag.fit(
      g_obs,
      lengths=g_lengths,
      options=@hmm.FitOptions::default(
        n_iter=5,
        tol=0.0,
        params="stmcw",
        init_params="",
      ),
    ),
  )
  let gmmd_cert = ok_or_raise(
    gmmd_em5.audit(g_obs, lengths=g_lengths, history=gmmd_hist5),
  )

  let gmm_sph = ok_or_raise(
    @hmm.GMMHMM::new(
      [0.55, 0.45],
      [[0.85, 0.15], [0.18, 0.82]],
      [[0.6, 0.4], [0.35, 0.65]],
      [[[0.8, 0.3], [1.6, 1.1]], [[-1.5, -0.7], [-2.3, -1.4]]],
      @hmm.GmmSphericalCov([[0.42, 0.38], [0.48, 0.44]]),
      min_covar=1.0e-6,
    ),
  )
  let gmms_ss = ok_or_raise(gmm_sph.score_samples(g_obs, lengths=g_lengths))
  let gmms_filt = ok_or_raise(gmm_sph.filter_proba(g_obs, lengths=g_lengths))
  let gmms_vit = ok_or_raise(gmm_sph.decode(g_obs, lengths=g_lengths))
  let (gmms_em5, gmms_hist5) = ok_or_raise(
    gmm_sph.fit(
      g_obs,
      lengths=g_lengths,
      options=@hmm.FitOptions::default(
        n_iter=5,
        tol=0.0,
        params="stmcw",
        init_params="",
      ),
    ),
  )
  let gmms_cert = ok_or_raise(
    gmms_em5.audit(g_obs, lengths=g_lengths, history=gmms_hist5),
  )

  let gmm_tied = ok_or_raise(
    @hmm.GMMHMM::new(
      [0.55, 0.45],
      [[0.85, 0.15], [0.18, 0.82]],
      [[0.6, 0.4], [0.35, 0.65]],
      [[[0.8, 0.3], [1.6, 1.1]], [[-1.5, -0.7], [-2.3, -1.4]]],
      @hmm.GmmTiedCov([
        [[0.46, 0.08], [0.08, 0.39]],
        [[0.52, -0.05], [-0.05, 0.44]],
      ]),
      min_covar=1.0e-6,
    ),
  )
  let gmmt_ss = ok_or_raise(gmm_tied.score_samples(g_obs, lengths=g_lengths))
  let gmmt_filt = ok_or_raise(gmm_tied.filter_proba(g_obs, lengths=g_lengths))
  let gmmt_vit = ok_or_raise(gmm_tied.decode(g_obs, lengths=g_lengths))
  let (gmmt_em5, gmmt_hist5) = ok_or_raise(
    gmm_tied.fit(
      g_obs,
      lengths=g_lengths,
      options=@hmm.FitOptions::default(
        n_iter=5,
        tol=0.0,
        params="stmcw",
        init_params="",
      ),
    ),
  )
  let gmmt_cert = ok_or_raise(
    gmmt_em5.audit(g_obs, lengths=g_lengths, history=gmmt_hist5),
  )

  // 5. Real-world USGS 1900-2006 Worldwide Major Earthquakes (PoissonHMM, T=107)
  let (usgs_model, usgs_obs) = @hmm.benchmark_usgs_earthquakes()
  let usgs_ss = ok_or_raise(usgs_model.score_samples(usgs_obs))
  let usgs_filt = ok_or_raise(usgs_model.filter_proba(usgs_obs))
  let usgs_vit = ok_or_raise(usgs_model.decode(usgs_obs))
  let (usgs_em10, usgs_hist10) = ok_or_raise(
    usgs_model.fit(
      usgs_obs,
      options=@hmm.FitOptions::default(
        n_iter=10,
        tol=0.0,
        params="stl",
        init_params="",
      ),
    ),
  )
  let usgs_cert = ok_or_raise(usgs_em10.audit(usgs_obs, history=usgs_hist10))
  let usgs_aic = ok_or_raise(usgs_model.aic(usgs_obs))
  let usgs_bic = ok_or_raise(usgs_model.bic(usgs_obs))

  // 6. Real-world Yellowstone Old Faithful Geyser (GaussianHMM Full, T=272, D=2)
  let (of_model, of_obs) = @hmm.benchmark_old_faithful()
  let of_ss = ok_or_raise(of_model.score_samples(of_obs))
  let of_filt = ok_or_raise(of_model.filter_proba(of_obs))
  let of_vit = ok_or_raise(of_model.decode(of_obs))
  let (of_em10, of_hist10) = ok_or_raise(
    of_model.fit(
      of_obs,
      options=@hmm.FitOptions::default(
        n_iter=10,
        tol=0.0,
        params="stmc",
        init_params="",
      ),
    ),
  )
  let of_cert = ok_or_raise(of_em10.audit(of_obs, history=of_hist10))
  let of_aic = ok_or_raise(of_model.aic(of_obs))
  let of_bic = ok_or_raise(of_model.bic(of_obs))

  let all_certified = cat_cert.certified &&
    gf_cert.certified &&
    gd_cert.certified &&
    gs_cert.certified &&
    gt_cert.certified &&
    p_cert.certified &&
    gmmf_cert.certified &&
    gmmd_cert.certified &&
    gmms_cert.certified &&
    gmmt_cert.certified &&
    usgs_cert.certified &&
    of_cert.certified

  let out : Json = {
    "schema": ToJson::to_json("moonbit.hmm.audit_suite.v1"),
    "all_certified": ToJson::to_json(all_certified),
    "categorical": {
      "initial_log_prob": ToJson::to_json(cat_ss.log_prob),
      "posteriors": ToJson::to_json(cat_ss.posteriors),
      "filtered": ToJson::to_json(cat_filt),
      "viterbi_log_prob": ToJson::to_json(cat_vit.log_prob),
      "viterbi_states": ToJson::to_json(cat_vit.states),
      "map_score": ToJson::to_json(cat_map.log_prob),
      "map_states": ToJson::to_json(cat_map.states),
      "stationary": ToJson::to_json(cat_pi),
      "aic": ToJson::to_json(cat_aic),
      "bic": ToJson::to_json(cat_bic),
      "em5_history": ToJson::to_json(cat_hist5),
      "em5_model": cat_em5.to_json_value(),
      "audit": ToJson::to_json(cat_cert),
    },
    "gaussian_full": {
      "initial_log_prob": ToJson::to_json(gf_ss.log_prob),
      "posteriors": ToJson::to_json(gf_ss.posteriors),
      "filtered": ToJson::to_json(gf_filt),
      "viterbi_log_prob": ToJson::to_json(gf_vit.log_prob),
      "viterbi_states": ToJson::to_json(gf_vit.states),
      "aic": ToJson::to_json(gf_aic),
      "bic": ToJson::to_json(gf_bic),
      "em5_history": ToJson::to_json(gf_hist5),
      "em5_model": gf_em5.to_json_value(),
      "audit": ToJson::to_json(gf_cert),
    },
    "gaussian_diag": {
      "initial_log_prob": ToJson::to_json(gd_ss.log_prob),
      "posteriors": ToJson::to_json(gd_ss.posteriors),
      "filtered": ToJson::to_json(gd_filt),
      "viterbi_log_prob": ToJson::to_json(gd_vit.log_prob),
      "viterbi_states": ToJson::to_json(gd_vit.states),
      "aic": ToJson::to_json(gd_aic),
      "bic": ToJson::to_json(gd_bic),
      "em5_history": ToJson::to_json(gd_hist5),
      "em5_model": gd_em5.to_json_value(),
      "audit": ToJson::to_json(gd_cert),
    },
    "gaussian_spherical": {
      "initial_log_prob": ToJson::to_json(gs_ss.log_prob),
      "posteriors": ToJson::to_json(gs_ss.posteriors),
      "filtered": ToJson::to_json(gs_filt),
      "viterbi_log_prob": ToJson::to_json(gs_vit.log_prob),
      "viterbi_states": ToJson::to_json(gs_vit.states),
      "aic": ToJson::to_json(gs_aic),
      "bic": ToJson::to_json(gs_bic),
      "em5_history": ToJson::to_json(gs_hist5),
      "em5_model": gs_em5.to_json_value(),
      "audit": ToJson::to_json(gs_cert),
    },
    "gaussian_tied": {
      "initial_log_prob": ToJson::to_json(gt_ss.log_prob),
      "posteriors": ToJson::to_json(gt_ss.posteriors),
      "filtered": ToJson::to_json(gt_filt),
      "viterbi_log_prob": ToJson::to_json(gt_vit.log_prob),
      "viterbi_states": ToJson::to_json(gt_vit.states),
      "aic": ToJson::to_json(gt_aic),
      "bic": ToJson::to_json(gt_bic),
      "em5_history": ToJson::to_json(gt_hist5),
      "em5_model": gt_em5.to_json_value(),
      "audit": ToJson::to_json(gt_cert),
    },
    "poisson": {
      "initial_log_prob": ToJson::to_json(p_ss.log_prob),
      "posteriors": ToJson::to_json(p_ss.posteriors),
      "filtered": ToJson::to_json(p_filt),
      "viterbi_log_prob": ToJson::to_json(p_vit.log_prob),
      "viterbi_states": ToJson::to_json(p_vit.states),
      "aic": ToJson::to_json(p_aic),
      "bic": ToJson::to_json(p_bic),
      "em5_history": ToJson::to_json(p_hist5),
      "em5_model": p_em5.to_json_value(),
      "audit": ToJson::to_json(p_cert),
    },
    "gmm_full": {
      "initial_log_prob": ToJson::to_json(gmmf_ss.log_prob),
      "posteriors": ToJson::to_json(gmmf_ss.posteriors),
      "filtered": ToJson::to_json(gmmf_filt),
      "viterbi_log_prob": ToJson::to_json(gmmf_vit.log_prob),
      "viterbi_states": ToJson::to_json(gmmf_vit.states),
      "em5_history": ToJson::to_json(gmmf_hist5),
      "em5_model": gmmf_em5.to_json_value(),
      "audit": ToJson::to_json(gmmf_cert),
    },
    "gmm_diag": {
      "initial_log_prob": ToJson::to_json(gmmd_ss.log_prob),
      "posteriors": ToJson::to_json(gmmd_ss.posteriors),
      "filtered": ToJson::to_json(gmmd_filt),
      "viterbi_log_prob": ToJson::to_json(gmmd_vit.log_prob),
      "viterbi_states": ToJson::to_json(gmmd_vit.states),
      "em5_history": ToJson::to_json(gmmd_hist5),
      "em5_model": gmmd_em5.to_json_value(),
      "audit": ToJson::to_json(gmmd_cert),
    },
    "gmm_spherical": {
      "initial_log_prob": ToJson::to_json(gmms_ss.log_prob),
      "posteriors": ToJson::to_json(gmms_ss.posteriors),
      "filtered": ToJson::to_json(gmms_filt),
      "viterbi_log_prob": ToJson::to_json(gmms_vit.log_prob),
      "viterbi_states": ToJson::to_json(gmms_vit.states),
      "em5_history": ToJson::to_json(gmms_hist5),
      "em5_model": gmms_em5.to_json_value(),
      "audit": ToJson::to_json(gmms_cert),
    },
    "gmm_tied": {
      "initial_log_prob": ToJson::to_json(gmmt_ss.log_prob),
      "posteriors": ToJson::to_json(gmmt_ss.posteriors),
      "filtered": ToJson::to_json(gmmt_filt),
      "viterbi_log_prob": ToJson::to_json(gmmt_vit.log_prob),
      "viterbi_states": ToJson::to_json(gmmt_vit.states),
      "em5_history": ToJson::to_json(gmmt_hist5),
      "em5_model": gmmt_em5.to_json_value(),
      "audit": ToJson::to_json(gmmt_cert),
    },
    "usgs_earthquakes": {
      "initial_log_prob": ToJson::to_json(usgs_ss.log_prob),
      "posteriors": ToJson::to_json(usgs_ss.posteriors),
      "filtered": ToJson::to_json(usgs_filt),
      "viterbi_log_prob": ToJson::to_json(usgs_vit.log_prob),
      "viterbi_states": ToJson::to_json(usgs_vit.states),
      "aic": ToJson::to_json(usgs_aic),
      "bic": ToJson::to_json(usgs_bic),
      "em5_history": ToJson::to_json(usgs_hist10),
      "em5_model": usgs_em10.to_json_value(),
      "audit": ToJson::to_json(usgs_cert),
    },
    "old_faithful": {
      "initial_log_prob": ToJson::to_json(of_ss.log_prob),
      "posteriors": ToJson::to_json(of_ss.posteriors),
      "filtered": ToJson::to_json(of_filt),
      "viterbi_log_prob": ToJson::to_json(of_vit.log_prob),
      "viterbi_states": ToJson::to_json(of_vit.states),
      "aic": ToJson::to_json(of_aic),
      "bic": ToJson::to_json(of_bic),
      "em5_history": ToJson::to_json(of_hist10),
      "em5_model": of_em10.to_json_value(),
      "audit": ToJson::to_json(of_cert),
    },
  }
  println(out.stringify())
}

///|
fn main {
  run() catch {
    RunError(msg) => println("ERROR: " + msg)
  }
}

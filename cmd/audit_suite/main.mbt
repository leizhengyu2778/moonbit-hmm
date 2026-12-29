///|
/// Emit comprehensive deterministic inference, Baum-Welch EM, and probability-conservation
/// audit JSON across all four HMM families and all four Gaussian covariance types.
/// Consumed directly by `verification/verify_oracle.py` for independent NumPy/SciPy and
/// upstream `hmmlearn` cross-verification across JS, Wasm-GC, and Native backends.
fn main {
  // 1. CategoricalHMM (fixed parameters & multi-sequence batch for exact oracle matching)
  let cat_model = @hmm.CategoricalHMM::new(
    [0.6, 0.4],
    [[0.75, 0.25], [0.20, 0.80]],
    [[0.60, 0.25, 0.15], [0.10, 0.30, 0.60]],
  ).unwrap()
  let cat_obs : Array[Int32] = [
    0, 0, 1, 0, 2, 2, 2, 1, 2, 0, 0, 0, 1, 2, 2, 1, 0, 0, 2, 2, 2, 2, 1, 0,
  ]
  let cat_lengths : Array[Int32] = [14, 10]
  let cat_ss = cat_model.score_samples(cat_obs, lengths=cat_lengths).unwrap()
  let cat_filt = cat_model.filter_proba(cat_obs, lengths=cat_lengths).unwrap()
  let cat_vit = cat_model
    .decode(cat_obs, lengths=cat_lengths, algorithm=@hmm.Viterbi)
    .unwrap()
  let cat_map = cat_model
    .decode(cat_obs, lengths=cat_lengths, algorithm=@hmm.Map)
    .unwrap()
  let cat_pi = cat_model.stationary_distribution().unwrap()
  let (cat_em5, cat_hist5) = cat_model
    .fit(
      cat_obs,
      lengths=cat_lengths,
      options=@hmm.FitOptions::default(
        n_iter=5,
        tol=0.0,
        params="ste",
        init_params="",
      ),
    )
    .unwrap()
  let cat_cert = cat_em5
    .audit(cat_obs, lengths=cat_lengths, history=cat_hist5)
    .unwrap()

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

  let g_full = @hmm.GaussianHMM::new(
    g_start,
    g_trans,
    g_means,
    @hmm.FullCov([[[0.50, 0.15], [0.15, 0.40]], [[0.60, -0.10], [-0.10, 0.45]]]),
    min_covar=1.0e-6,
  ).unwrap()
  let gf_ss = g_full.score_samples(g_obs, lengths=g_lengths).unwrap()
  let gf_filt = g_full.filter_proba(g_obs, lengths=g_lengths).unwrap()
  let gf_vit = g_full.decode(g_obs, lengths=g_lengths).unwrap()
  let (gf_em5, gf_hist5) = g_full
    .fit(
      g_obs,
      lengths=g_lengths,
      options=@hmm.FitOptions::default(
        n_iter=5,
        tol=0.0,
        params="stmc",
        init_params="",
      ),
    )
    .unwrap()
  let gf_cert = gf_em5
    .audit(g_obs, lengths=g_lengths, history=gf_hist5)
    .unwrap()

  let g_diag = @hmm.GaussianHMM::new(
    g_start,
    g_trans,
    g_means,
    @hmm.DiagCov([[0.50, 0.40], [0.60, 0.45]]),
    min_covar=1.0e-6,
  ).unwrap()
  let gd_ss = g_diag.score_samples(g_obs, lengths=g_lengths).unwrap()
  let gd_filt = g_diag.filter_proba(g_obs, lengths=g_lengths).unwrap()
  let gd_vit = g_diag.decode(g_obs, lengths=g_lengths).unwrap()
  let (gd_em5, gd_hist5) = g_diag
    .fit(
      g_obs,
      lengths=g_lengths,
      options=@hmm.FitOptions::default(
        n_iter=5,
        tol=0.0,
        params="stmc",
        init_params="",
      ),
    )
    .unwrap()
  let gd_cert = gd_em5
    .audit(g_obs, lengths=g_lengths, history=gd_hist5)
    .unwrap()

  let g_sph = @hmm.GaussianHMM::new(
    g_start,
    g_trans,
    g_means,
    @hmm.SphericalCov([0.45, 0.55]),
    min_covar=1.0e-6,
  ).unwrap()
  let gs_ss = g_sph.score_samples(g_obs, lengths=g_lengths).unwrap()
  let gs_filt = g_sph.filter_proba(g_obs, lengths=g_lengths).unwrap()
  let gs_vit = g_sph.decode(g_obs, lengths=g_lengths).unwrap()
  let (gs_em5, gs_hist5) = g_sph
    .fit(
      g_obs,
      lengths=g_lengths,
      options=@hmm.FitOptions::default(
        n_iter=5,
        tol=0.0,
        params="stmc",
        init_params="",
      ),
    )
    .unwrap()
  let gs_cert = gs_em5
    .audit(g_obs, lengths=g_lengths, history=gs_hist5)
    .unwrap()

  let g_tied = @hmm.GaussianHMM::new(
    g_start,
    g_trans,
    g_means,
    @hmm.TiedCov([[0.55, 0.08], [0.08, 0.42]]),
    min_covar=1.0e-6,
  ).unwrap()
  let gt_ss = g_tied.score_samples(g_obs, lengths=g_lengths).unwrap()
  let gt_filt = g_tied.filter_proba(g_obs, lengths=g_lengths).unwrap()
  let gt_vit = g_tied.decode(g_obs, lengths=g_lengths).unwrap()
  let (gt_em5, gt_hist5) = g_tied
    .fit(
      g_obs,
      lengths=g_lengths,
      options=@hmm.FitOptions::default(
        n_iter=5,
        tol=0.0,
        params="stmc",
        init_params="",
      ),
    )
    .unwrap()
  let gt_cert = gt_em5
    .audit(g_obs, lengths=g_lengths, history=gt_hist5)
    .unwrap()

  // 3. PoissonHMM (2D counts incl. large counts k > 20 exercising Lanczos lgamma)
  let p_model = @hmm.PoissonHMM::new([0.5, 0.5], [[0.85, 0.15], [0.20, 0.80]], [
    [2.5, 1.2],
    [18.0, 26.0],
  ]).unwrap()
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
  let p_ss = p_model.score_samples(p_obs).unwrap()
  let p_filt = p_model.filter_proba(p_obs).unwrap()
  let p_vit = p_model.decode(p_obs).unwrap()
  let (p_em5, p_hist5) = p_model
    .fit(
      p_obs,
      options=@hmm.FitOptions::default(
        n_iter=5,
        tol=0.0,
        params="stl",
        init_params="",
      ),
    )
    .unwrap()
  let p_cert = p_em5.audit(p_obs, history=p_hist5).unwrap()

  // 4. GMMHMM across ALL 4 covariance types (Full, Diag, Spherical, Tied)
  let gmm_full = @hmm.GMMHMM::new(
    [0.55, 0.45],
    [[0.85, 0.15], [0.18, 0.82]],
    [[0.6, 0.4], [0.35, 0.65]],
    [[[0.8, 0.3], [1.6, 1.1]], [[-1.5, -0.7], [-2.3, -1.4]]],
    @hmm.GmmFullCov([
      [[[0.45, 0.10], [0.10, 0.35]], [[0.40, -0.05], [-0.05, 0.38]]],
      [[[0.50, 0.08], [0.08, 0.42]], [[0.48, -0.06], [-0.06, 0.45]]],
    ]),
    min_covar=1.0e-6,
  ).unwrap()
  let gmmf_ss = gmm_full.score_samples(g_obs, lengths=g_lengths).unwrap()
  let gmmf_filt = gmm_full.filter_proba(g_obs, lengths=g_lengths).unwrap()
  let gmmf_vit = gmm_full.decode(g_obs, lengths=g_lengths).unwrap()
  let (gmmf_em5, gmmf_hist5) = gmm_full
    .fit(
      g_obs,
      lengths=g_lengths,
      options=@hmm.FitOptions::default(
        n_iter=5,
        tol=0.0,
        params="stmcw",
        init_params="",
      ),
    )
    .unwrap()
  let gmmf_cert = gmmf_em5
    .audit(g_obs, lengths=g_lengths, history=gmmf_hist5)
    .unwrap()

  let gmm_diag = @hmm.GMMHMM::new(
    [0.55, 0.45],
    [[0.85, 0.15], [0.18, 0.82]],
    [[0.6, 0.4], [0.35, 0.65]],
    [[[0.8, 0.3], [1.6, 1.1]], [[-1.5, -0.7], [-2.3, -1.4]]],
    @hmm.GmmDiagCov([[[0.45, 0.35], [0.40, 0.38]], [[0.50, 0.42], [0.48, 0.45]]]),
    min_covar=1.0e-6,
  ).unwrap()
  let gmmd_ss = gmm_diag.score_samples(g_obs, lengths=g_lengths).unwrap()
  let gmmd_filt = gmm_diag.filter_proba(g_obs, lengths=g_lengths).unwrap()
  let gmmd_vit = gmm_diag.decode(g_obs, lengths=g_lengths).unwrap()
  let (gmmd_em5, gmmd_hist5) = gmm_diag
    .fit(
      g_obs,
      lengths=g_lengths,
      options=@hmm.FitOptions::default(
        n_iter=5,
        tol=0.0,
        params="stmcw",
        init_params="",
      ),
    )
    .unwrap()
  let gmmd_cert = gmmd_em5
    .audit(g_obs, lengths=g_lengths, history=gmmd_hist5)
    .unwrap()

  let gmm_sph = @hmm.GMMHMM::new(
    [0.55, 0.45],
    [[0.85, 0.15], [0.18, 0.82]],
    [[0.6, 0.4], [0.35, 0.65]],
    [[[0.8, 0.3], [1.6, 1.1]], [[-1.5, -0.7], [-2.3, -1.4]]],
    @hmm.GmmSphericalCov([[0.42, 0.38], [0.48, 0.44]]),
    min_covar=1.0e-6,
  ).unwrap()
  let gmms_ss = gmm_sph.score_samples(g_obs, lengths=g_lengths).unwrap()
  let gmms_filt = gmm_sph.filter_proba(g_obs, lengths=g_lengths).unwrap()
  let gmms_vit = gmm_sph.decode(g_obs, lengths=g_lengths).unwrap()
  let (gmms_em5, gmms_hist5) = gmm_sph
    .fit(
      g_obs,
      lengths=g_lengths,
      options=@hmm.FitOptions::default(
        n_iter=5,
        tol=0.0,
        params="stmcw",
        init_params="",
      ),
    )
    .unwrap()
  let gmms_cert = gmms_em5
    .audit(g_obs, lengths=g_lengths, history=gmms_hist5)
    .unwrap()

  let gmm_tied = @hmm.GMMHMM::new(
    [0.55, 0.45],
    [[0.85, 0.15], [0.18, 0.82]],
    [[0.6, 0.4], [0.35, 0.65]],
    [[[0.8, 0.3], [1.6, 1.1]], [[-1.5, -0.7], [-2.3, -1.4]]],
    @hmm.GmmTiedCov([
      [[0.46, 0.08], [0.08, 0.39]],
      [[0.52, -0.05], [-0.05, 0.44]],
    ]),
    min_covar=1.0e-6,
  ).unwrap()
  let gmmt_ss = gmm_tied.score_samples(g_obs, lengths=g_lengths).unwrap()
  let gmmt_filt = gmm_tied.filter_proba(g_obs, lengths=g_lengths).unwrap()
  let gmmt_vit = gmm_tied.decode(g_obs, lengths=g_lengths).unwrap()
  let (gmmt_em5, gmmt_hist5) = gmm_tied
    .fit(
      g_obs,
      lengths=g_lengths,
      options=@hmm.FitOptions::default(
        n_iter=5,
        tol=0.0,
        params="stmcw",
        init_params="",
      ),
    )
    .unwrap()
  let gmmt_cert = gmmt_em5
    .audit(g_obs, lengths=g_lengths, history=gmmt_hist5)
    .unwrap()

  // 5. Real-world USGS 1900-2006 Worldwide Major Earthquakes (PoissonHMM, T=107)
  let (usgs_model, usgs_obs) = @hmm.benchmark_usgs_earthquakes()
  let usgs_ss = usgs_model.score_samples(usgs_obs).unwrap()
  let usgs_filt = usgs_model.filter_proba(usgs_obs).unwrap()
  let usgs_vit = usgs_model.decode(usgs_obs).unwrap()
  let (usgs_em10, usgs_hist10) = usgs_model
    .fit(
      usgs_obs,
      options=@hmm.FitOptions::default(
        n_iter=10,
        tol=0.0,
        params="stl",
        init_params="",
      ),
    )
    .unwrap()
  let usgs_cert = usgs_em10.audit(usgs_obs, history=usgs_hist10).unwrap()

  // 6. Real-world Yellowstone Old Faithful Geyser 1985 (GaussianHMM Full, T=272, D=2)
  let (of_model, of_obs) = @hmm.benchmark_old_faithful()
  let of_ss = of_model.score_samples(of_obs).unwrap()
  let of_filt = of_model.filter_proba(of_obs).unwrap()
  let of_vit = of_model.decode(of_obs).unwrap()
  let (of_em10, of_hist10) = of_model
    .fit(
      of_obs,
      options=@hmm.FitOptions::default(
        n_iter=10,
        tol=0.0,
        params="stmc",
        init_params="",
      ),
    )
    .unwrap()
  let of_cert = of_em10.audit(of_obs, history=of_hist10).unwrap()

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
      "aic": ToJson::to_json(
        cat_model.aic(cat_obs, lengths=cat_lengths).unwrap(),
      ),
      "bic": ToJson::to_json(
        cat_model.bic(cat_obs, lengths=cat_lengths).unwrap(),
      ),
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
      "aic": ToJson::to_json(g_full.aic(g_obs, lengths=g_lengths).unwrap()),
      "bic": ToJson::to_json(g_full.bic(g_obs, lengths=g_lengths).unwrap()),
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
      "aic": ToJson::to_json(g_diag.aic(g_obs, lengths=g_lengths).unwrap()),
      "bic": ToJson::to_json(g_diag.bic(g_obs, lengths=g_lengths).unwrap()),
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
      "aic": ToJson::to_json(g_sph.aic(g_obs, lengths=g_lengths).unwrap()),
      "bic": ToJson::to_json(g_sph.bic(g_obs, lengths=g_lengths).unwrap()),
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
      "aic": ToJson::to_json(g_tied.aic(g_obs, lengths=g_lengths).unwrap()),
      "bic": ToJson::to_json(g_tied.bic(g_obs, lengths=g_lengths).unwrap()),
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
      "aic": ToJson::to_json(p_model.aic(p_obs).unwrap()),
      "bic": ToJson::to_json(p_model.bic(p_obs).unwrap()),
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
      "aic": ToJson::to_json(usgs_model.aic(usgs_obs).unwrap()),
      "bic": ToJson::to_json(usgs_model.bic(usgs_obs).unwrap()),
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
      "aic": ToJson::to_json(of_model.aic(of_obs).unwrap()),
      "bic": ToJson::to_json(of_model.bic(of_obs).unwrap()),
      "em5_history": ToJson::to_json(of_hist10),
      "em5_model": of_em10.to_json_value(),
      "audit": ToJson::to_json(of_cert),
    },
  }
  println(out.stringify())
}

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

  // 4. GMMHMM (Diag & Full covariances, 2 states x 2 mixtures x 2 features)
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

  let all_certified = cat_cert.certified &&
    gf_cert.certified &&
    gd_cert.certified &&
    gs_cert.certified &&
    gt_cert.certified &&
    p_cert.certified &&
    gmmf_cert.certified &&
    gmmd_cert.certified

  let out : Json = {
    "schema": ToJson::to_json("moonbit.hmm.audit_suite.v1"),
    "all_certified": ToJson::to_json(all_certified),
    "categorical": {
      "initial_log_prob": ToJson::to_json(cat_ss.log_prob),
      "posteriors": ToJson::to_json(cat_ss.posteriors),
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
      "viterbi_log_prob": ToJson::to_json(gmmf_vit.log_prob),
      "viterbi_states": ToJson::to_json(gmmf_vit.states),
      "em5_history": ToJson::to_json(gmmf_hist5),
      "em5_model": gmmf_em5.to_json_value(),
      "audit": ToJson::to_json(gmmf_cert),
    },
    "gmm_diag": {
      "initial_log_prob": ToJson::to_json(gmmd_ss.log_prob),
      "posteriors": ToJson::to_json(gmmd_ss.posteriors),
      "viterbi_log_prob": ToJson::to_json(gmmd_vit.log_prob),
      "viterbi_states": ToJson::to_json(gmmd_vit.states),
      "em5_history": ToJson::to_json(gmmd_hist5),
      "em5_model": gmmd_em5.to_json_value(),
      "audit": ToJson::to_json(gmmd_cert),
    },
  }
  println(out.stringify())
}

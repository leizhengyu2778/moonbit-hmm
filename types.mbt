///|
/// Structured error type returned by all `leizhengyu2778/hmm` APIs on invalid parameters,
/// malformed observations, numerical failures, or strict JSON schema violations.
#derive(Debug, Eq, ToJson)
pub(all) enum HmmError {
  InvalidDimension(String)
  InvalidProbability(String)
  InvalidCovariance(String)
  InvalidObservation(String)
  InvalidLengths(String)
  InvalidParameter(String)
  NumericalError(String)
  JsonParseError(String)
  JsonSchemaError(String)
}

///|
/// Covariance parameterization for `GaussianHMM` and `GMMHMM`, matching `hmmlearn`.
#derive(Debug, Eq, ToJson)
pub(all) enum CovarianceType {
  /// Single isotropic variance scalar per component (or per mixture component).
  Spherical
  /// Diagonal covariance vector per component (or per mixture component).
  Diag
  /// Unrestricted symmetric positive-definite matrix per component (or per mixture).
  Full
  /// Shared symmetric positive-definite covariance matrix (across all states in
  /// `GaussianHMM`, or across all mixtures within each state in `GMMHMM`).
  Tied
}

///|
/// State-sequence decoding algorithm, matching `hmmlearn`'s `algorithm` parameter.
#derive(Debug, Eq, ToJson)
pub(all) enum DecodeAlgorithm {
  /// Viterbi dynamic programming: finds the globally most probable joint state path.
  Viterbi
  /// Maximum A Posteriori (forward-backward smoothing): picks argmax_i gamma_t(i) per frame.
  Map
}

///|
/// Configuration for Baum-Welch EM parameter estimation (`fit`), matching `hmmlearn`.
#derive(Debug, Eq, ToJson)
pub(all) struct FitOptions {
  /// Maximum number of EM iterations.
  n_iter : Int32
  /// Convergence tolerance on log-likelihood gain `ll[k] - ll[k-1] < tol`.
  tol : Double
  /// Characters selecting which parameters to update during M-step:
  /// `'s'` = startprob, `'t'` = transmat, `'e'` = emissionprob (Categorical),
  /// `'m'` = means, `'c'` = covars (Gaussian/GMM), `'w'` = weights (GMM), `'l'` = lambdas (Poisson).
  params : String
  /// Characters selecting which parameters to re-initialize before EM begins.
  /// Pass `""` to start EM directly from the model's current parameters.
  init_params : String
  /// Dirichlet prior concentration for `startprob` (`1.0` = MLE, `> 1.0` = smoothing).
  startprob_prior : Double
  /// Dirichlet prior concentration for each row of `transmat` (`1.0` = MLE).
  transmat_prior : Double
  /// Deterministic SplitMix64 seed used for parameter initialization.
  seed : UInt64
}

///|
/// Build `FitOptions` with clean defaults matching `hmmlearn`.
pub fn FitOptions::default(
  n_iter~ : Int32 = 100,
  tol~ : Double = 1.0e-4,
  params~ : String = "stmcwel",
  init_params~ : String = "",
  startprob_prior~ : Double = 1.0,
  transmat_prior~ : Double = 1.0,
  seed~ : UInt64 = 42UL,
) -> FitOptions {
  { n_iter, tol, params, init_params, startprob_prior, transmat_prior, seed, }
}

///|
/// Output of log-space Forward algorithm on a single observation sequence.
#derive(Debug, Eq, ToJson)
pub(all) struct ForwardResult {
  /// Total sequence log-likelihood `log P(X | model)`.
  log_prob : Double
  /// Forward log-probability lattice `alpha[t][i] = log P(x_0..x_t, z_t = i)`.
  fwd_lattice : Array[Array[Double]]
}

///|
/// Output of `score_samples`: total log-likelihood and per-frame state posteriors.
#derive(Debug, Eq, ToJson)
pub(all) struct ScoreSamplesResult {
  /// Sum of log-likelihoods across all sequences.
  log_prob : Double
  /// Per-frame state posterior probabilities `gamma[t][i] = P(z_t = i | X)`.
  posteriors : Array[Array[Double]]
}

///|
/// Output of `decode` (Viterbi or MAP state decoding).
#derive(Debug, Eq, ToJson)
pub(all) struct DecodeResult {
  /// Joint log-probability `log P(X, Z*)` for Viterbi, or `sum_t max_i gamma_t(i)` for MAP
  /// (matching `hmmlearn.base._AbstractHMM._decode_map`).
  log_prob : Double
  /// Most likely hidden state index per observation frame.
  states : Array[Int32]
  /// Decoder algorithm used.
  algorithm : DecodeAlgorithm
}

///|
/// Convergence and monotonicity trace recorded during Baum-Welch EM `fit`.
#derive(Debug, Eq, ToJson)
pub(all) struct FitHistory {
  /// Total data log-likelihood evaluated at the E-step of each EM iteration.
  log_likelihoods : Array[Double]
  /// Number of EM iterations executed.
  iterations : Int32
  /// Whether `ll[k] - ll[k-1] < tol` was reached before `n_iter`.
  converged : Bool
  /// Whether `ll[k] >= ll[k-1] - 1e-7 * max(1, |ll[k-1]|)` held at every step.
  monotone : Bool
  /// Maximum log-likelihood drop observed across consecutive EM steps (`0.0` if monotone).
  max_drop : Double
  /// Final log-likelihood evaluated on the fitted model after the last M-step.
  final_log_prob : Double
}

///|
/// Independent probability-conservation, positive-definiteness, and EM-monotonicity
/// verification certificate for any fitted or user-constructed HMM.
#derive(Debug, Eq, ToJson)
pub(all) struct HmmAuditCertificate {
  model_kind : String
  n_components : Int32
  n_features : Int32
  n_samples : Int32
  n_sequences : Int32
  /// `|sum_i startprob[i] - 1|`.
  startprob_sum_error : Double
  /// `max_i |sum_j transmat[i][j] - 1|`.
  max_transmat_row_error : Double
  /// `max_i |sum_k emissionprob[i][k] - 1|` (Categorical) or `max_i |sum_m weights[i][m] - 1|` (GMM).
  max_emission_norm_error : Double
  /// True iff all covariance matrices pass symmetry and Cholesky positive-definiteness checks.
  covariance_spd_ok : Bool
  /// `max_t |sum_i gamma[t][i] - 1|` across all observation frames.
  max_posterior_sum_error : Double
  /// `max_{t < T-1, i} |sum_j xi_t(i, j) - gamma_t(i)|` pairwise-to-marginal conservation residual.
  max_xi_marginal_error : Double
  /// `|log P_forward(X) - log P_backward(X)|` verifying exact forward-backward agreement.
  forward_backward_logprob_error : Double
  /// True iff no EM history was supplied or EM log-likelihood was monotonically non-decreasing.
  em_monotone : Bool
  /// Maximum consecutive EM log-likelihood drop (`0.0` when monotone or inference-only).
  em_max_drop : Double
  /// Total data log-likelihood `log P(X | model)`.
  log_likelihood : Double
  /// Akaike Information Criterion `-2 * log_likelihood + 2 * n_free_params`.
  aic : Double
  /// Bayesian Information Criterion `-2 * log_likelihood + n_free_params * ln(n_samples)`.
  bic : Double
  /// Overall pass/fail gate: all probability & forward-backward errors `< 1e-8`, SPD ok,
  /// EM monotone, and finite log-likelihood.
  certified : Bool
}

///|
/// Information criterion used to select optimal hidden state count `n_components`.
#derive(Debug, Eq, ToJson)
pub(all) enum ModelSelectionCriterion {
  /// Akaike Information Criterion (`-2 * LL + 2 * k`).
  Aic
  /// Bayesian Information Criterion (`-2 * LL + k * ln(T)`).
  Bic
}

///|
/// Evaluation record for one candidate `n_components` during automated model selection.
#derive(Debug, Eq, ToJson)
pub(all) struct ModelSelectionCandidate {
  n_components : Int32
  n_free_params : Int32
  log_likelihood : Double
  aic : Double
  bic : Double
  iterations : Int32
  converged : Bool
  certified : Bool
}

///|
/// Summary report returned by `select_best_*` comparing candidate state counts.
#derive(Debug, Eq, ToJson)
pub(all) struct ModelSelectionReport {
  model_kind : String
  criterion : ModelSelectionCriterion
  best_n_components : Int32
  candidates : Array[ModelSelectionCandidate]
}

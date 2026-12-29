///|
const SCHEMA_V1 : String = "moonbit.hmm.v1"

///|
fn strip_bom(text : String) -> String {
  if !text.is_empty() && text[0] == 0xFEFF {
    text.exact_view(start=1, end=text.length()).to_owned()
  } else {
    text
  }
}

///|
fn error_envelope(e : @hmm.HmmError) -> Json {
  {
    "ok": ToJson::to_json(false),
    "schema": ToJson::to_json(SCHEMA_V1),
    "error": ToJson::to_json(e),
  }
}

///|
fn resolve_algorithm(
  base : @hmm.DecodeAlgorithm,
  override_str : String,
) -> Result[@hmm.DecodeAlgorithm, @hmm.HmmError] {
  if override_str.is_empty() {
    Ok(base)
  } else {
    match override_str {
      "viterbi" | "Viterbi" => Ok(@hmm.Viterbi)
      "map" | "Map" | "MAP" => Ok(@hmm.Map)
      _ =>
        Err(
          @hmm.InvalidParameter(
            "unknown algorithm '" + override_str + "' (expected viterbi|map)",
          ),
        )
    }
  }
}

///|
/// Parse and validate an HMM JSON workload (model, observations, lengths, fit_options).
#export_name("validate_workload_json")
pub fn validate_workload_json(workload_text : String) -> String {
  let clean = strip_bom(workload_text)
  let out : Json = match @hmm.HmmWorkload::from_json_string(clean) {
    Err(e) => error_envelope(e)
    Ok(wl) =>
      match (wl.model, wl.observations) {
        (@hmm.Categorical(m), @hmm.CategoricalObs(obs)) =>
          match m.score(obs, lengths?=wl.lengths) {
            Err(e) => error_envelope(e)
            Ok(_) =>
              {
                "ok": ToJson::to_json(true),
                "schema": ToJson::to_json(SCHEMA_V1),
                "summary": {
                  "model_type": ToJson::to_json("categorical"),
                  "n_components": ToJson::to_json(m.n_components),
                  "n_features": ToJson::to_json(m.n_features),
                  "n_samples": ToJson::to_json(obs.length()),
                  "n_free_params": ToJson::to_json(m.n_free_params()),
                },
              }
          }
        (@hmm.Gaussian(m), @hmm.ContinuousObs(obs)) =>
          match m.score(obs, lengths?=wl.lengths) {
            Err(e) => error_envelope(e)
            Ok(_) =>
              {
                "ok": ToJson::to_json(true),
                "schema": ToJson::to_json(SCHEMA_V1),
                "summary": {
                  "model_type": ToJson::to_json("gaussian"),
                  "covariance_type": ToJson::to_json(m.covariance_type),
                  "n_components": ToJson::to_json(m.n_components),
                  "n_features": ToJson::to_json(m.n_features),
                  "n_samples": ToJson::to_json(obs.length()),
                  "n_free_params": ToJson::to_json(m.n_free_params()),
                },
              }
          }
        (@hmm.Poisson(m), @hmm.CountObs(obs)) =>
          match m.score(obs, lengths?=wl.lengths) {
            Err(e) => error_envelope(e)
            Ok(_) =>
              {
                "ok": ToJson::to_json(true),
                "schema": ToJson::to_json(SCHEMA_V1),
                "summary": {
                  "model_type": ToJson::to_json("poisson"),
                  "n_components": ToJson::to_json(m.n_components),
                  "n_features": ToJson::to_json(m.n_features),
                  "n_samples": ToJson::to_json(obs.length()),
                  "n_free_params": ToJson::to_json(m.n_free_params()),
                },
              }
          }
        (@hmm.Gmm(m), @hmm.ContinuousObs(obs)) =>
          match m.score(obs, lengths?=wl.lengths) {
            Err(e) => error_envelope(e)
            Ok(_) =>
              {
                "ok": ToJson::to_json(true),
                "schema": ToJson::to_json(SCHEMA_V1),
                "summary": {
                  "model_type": ToJson::to_json("gmm"),
                  "covariance_type": ToJson::to_json(m.covariance_type),
                  "n_components": ToJson::to_json(m.n_components),
                  "n_mix": ToJson::to_json(m.n_mix),
                  "n_features": ToJson::to_json(m.n_features),
                  "n_samples": ToJson::to_json(obs.length()),
                  "n_free_params": ToJson::to_json(m.n_free_params()),
                },
              }
          }
        _ =>
          error_envelope(
            @hmm.JsonSchemaError("observations type does not match model_type"),
          )
      }
  }
  out.stringify()
}

///|
fn score_envelope(
  ss : @hmm.ScoreSamplesResult,
  n_free_params : Int32,
  n_samples : Int32,
  pi_res : Result[Array[Double], @hmm.HmmError],
) -> Json {
  let aic = -2.0 * ss.log_prob + 2.0 * n_free_params.to_double()
  let bic = -2.0 * ss.log_prob +
    n_free_params.to_double() * @hmm.safe_log(n_samples.to_double())
  match pi_res {
    Ok(pi) =>
      {
        "ok": ToJson::to_json(true),
        "schema": ToJson::to_json(SCHEMA_V1),
        "log_prob": ToJson::to_json(ss.log_prob),
        "posteriors": ToJson::to_json(ss.posteriors),
        "aic": ToJson::to_json(aic),
        "bic": ToJson::to_json(bic),
        "stationary_distribution": ToJson::to_json(pi),
      }
    Err(e) => error_envelope(e)
  }
}

///|
/// Score a workload: returns log-likelihood, state posteriors, AIC, BIC, and stationary distribution.
#export_name("score_workload_json")
pub fn score_workload_json(workload_text : String) -> String {
  let clean = strip_bom(workload_text)
  let out : Json = match @hmm.HmmWorkload::from_json_string(clean) {
    Err(e) => error_envelope(e)
    Ok(wl) =>
      match (wl.model, wl.observations) {
        (@hmm.Categorical(m), @hmm.CategoricalObs(obs)) =>
          match m.score_samples(obs, lengths?=wl.lengths) {
            Err(e) => error_envelope(e)
            Ok(ss) =>
              score_envelope(
                ss,
                m.n_free_params(),
                obs.length(),
                m.stationary_distribution(),
              )
          }
        (@hmm.Gaussian(m), @hmm.ContinuousObs(obs)) =>
          match m.score_samples(obs, lengths?=wl.lengths) {
            Err(e) => error_envelope(e)
            Ok(ss) =>
              score_envelope(
                ss,
                m.n_free_params(),
                obs.length(),
                m.stationary_distribution(),
              )
          }
        (@hmm.Poisson(m), @hmm.CountObs(obs)) =>
          match m.score_samples(obs, lengths?=wl.lengths) {
            Err(e) => error_envelope(e)
            Ok(ss) =>
              score_envelope(
                ss,
                m.n_free_params(),
                obs.length(),
                m.stationary_distribution(),
              )
          }
        (@hmm.Gmm(m), @hmm.ContinuousObs(obs)) =>
          match m.score_samples(obs, lengths?=wl.lengths) {
            Err(e) => error_envelope(e)
            Ok(ss) =>
              score_envelope(
                ss,
                m.n_free_params(),
                obs.length(),
                m.stationary_distribution(),
              )
          }
        _ =>
          error_envelope(
            @hmm.JsonSchemaError("observations type does not match model_type"),
          )
      }
  }
  out.stringify()
}

///|
fn filter_envelope(
  filtered : Array[Array[Double]],
  transmat : Array[Array[Double]],
) -> Json {
  if filtered.is_empty() {
    return error_envelope(
      @hmm.InvalidObservation("observation sequence must be non-empty"),
    )
  }
  let last = filtered[filtered.length() - 1]
  match @hmm.predict_next_state_proba(last, transmat) {
    Err(e) => error_envelope(e)
    Ok(next_proba) =>
      {
        "ok": ToJson::to_json(true),
        "schema": ToJson::to_json(SCHEMA_V1),
        "filtered": ToJson::to_json(filtered),
        "next_state_proba": ToJson::to_json(next_proba),
      }
  }
}

///|
/// Run causal online forward filtering P(z_t | x_0..x_t) and 1-step-ahead state prediction.
#export_name("filter_workload_json")
pub fn filter_workload_json(workload_text : String) -> String {
  let clean = strip_bom(workload_text)
  let out : Json = match @hmm.HmmWorkload::from_json_string(clean) {
    Err(e) => error_envelope(e)
    Ok(wl) =>
      match (wl.model, wl.observations) {
        (@hmm.Categorical(m), @hmm.CategoricalObs(obs)) =>
          match m.filter_proba(obs, lengths?=wl.lengths) {
            Err(e) => error_envelope(e)
            Ok(f) => filter_envelope(f, m.transmat)
          }
        (@hmm.Gaussian(m), @hmm.ContinuousObs(obs)) =>
          match m.filter_proba(obs, lengths?=wl.lengths) {
            Err(e) => error_envelope(e)
            Ok(f) => filter_envelope(f, m.transmat)
          }
        (@hmm.Poisson(m), @hmm.CountObs(obs)) =>
          match m.filter_proba(obs, lengths?=wl.lengths) {
            Err(e) => error_envelope(e)
            Ok(f) => filter_envelope(f, m.transmat)
          }
        (@hmm.Gmm(m), @hmm.ContinuousObs(obs)) =>
          match m.filter_proba(obs, lengths?=wl.lengths) {
            Err(e) => error_envelope(e)
            Ok(f) => filter_envelope(f, m.transmat)
          }
        _ =>
          error_envelope(
            @hmm.JsonSchemaError("observations type does not match model_type"),
          )
      }
  }
  out.stringify()
}

///|
/// Decode optimal hidden states (Viterbi or MAP) from a workload JSON document.
#export_name("decode_workload_json")
pub fn decode_workload_json(
  workload_text : String,
  algorithm_override : String,
) -> String {
  let clean = strip_bom(workload_text)
  let out : Json = match @hmm.HmmWorkload::from_json_string(clean) {
    Err(e) => error_envelope(e)
    Ok(wl) =>
      match resolve_algorithm(wl.algorithm, algorithm_override) {
        Err(e) => error_envelope(e)
        Ok(alg) => {
          let dec_res = match (wl.model, wl.observations) {
            (@hmm.Categorical(m), @hmm.CategoricalObs(obs)) =>
              m.decode(obs, lengths?=wl.lengths, algorithm=alg)
            (@hmm.Gaussian(m), @hmm.ContinuousObs(obs)) =>
              m.decode(obs, lengths?=wl.lengths, algorithm=alg)
            (@hmm.Poisson(m), @hmm.CountObs(obs)) =>
              m.decode(obs, lengths?=wl.lengths, algorithm=alg)
            (@hmm.Gmm(m), @hmm.ContinuousObs(obs)) =>
              m.decode(obs, lengths?=wl.lengths, algorithm=alg)
            _ =>
              Err(
                @hmm.JsonSchemaError(
                  "observations type does not match model_type",
                ),
              )
          }
          match dec_res {
            Err(e) => error_envelope(e)
            Ok(dec) =>
              {
                "ok": ToJson::to_json(true),
                "schema": ToJson::to_json(SCHEMA_V1),
                "decode": ToJson::to_json(dec),
              }
          }
        }
      }
  }
  out.stringify()
}

///|
/// Fit an HMM via Baum-Welch EM and return fitted model, EM history, and audit certificate.
#export_name("fit_workload_json")
pub fn fit_workload_json(workload_text : String) -> String {
  let clean = strip_bom(workload_text)
  let out : Json = match @hmm.HmmWorkload::from_json_string(clean) {
    Err(e) => error_envelope(e)
    Ok(wl) =>
      match (wl.model, wl.observations) {
        (@hmm.Categorical(m), @hmm.CategoricalObs(obs)) =>
          match m.fit(obs, lengths?=wl.lengths, options=wl.fit_options) {
            Err(e) => error_envelope(e)
            Ok((fitted, hist)) =>
              match fitted.audit(obs, lengths?=wl.lengths, history=hist) {
                Err(e) => error_envelope(e)
                Ok(cert) =>
                  {
                    "ok": ToJson::to_json(true),
                    "schema": ToJson::to_json(SCHEMA_V1),
                    "fitted_model": fitted.to_json_value(),
                    "history": ToJson::to_json(hist),
                    "audit": ToJson::to_json(cert),
                  }
              }
          }
        (@hmm.Gaussian(m), @hmm.ContinuousObs(obs)) =>
          match m.fit(obs, lengths?=wl.lengths, options=wl.fit_options) {
            Err(e) => error_envelope(e)
            Ok((fitted, hist)) =>
              match fitted.audit(obs, lengths?=wl.lengths, history=hist) {
                Err(e) => error_envelope(e)
                Ok(cert) =>
                  {
                    "ok": ToJson::to_json(true),
                    "schema": ToJson::to_json(SCHEMA_V1),
                    "fitted_model": fitted.to_json_value(),
                    "history": ToJson::to_json(hist),
                    "audit": ToJson::to_json(cert),
                  }
              }
          }
        (@hmm.Poisson(m), @hmm.CountObs(obs)) =>
          match m.fit(obs, lengths?=wl.lengths, options=wl.fit_options) {
            Err(e) => error_envelope(e)
            Ok((fitted, hist)) =>
              match fitted.audit(obs, lengths?=wl.lengths, history=hist) {
                Err(e) => error_envelope(e)
                Ok(cert) =>
                  {
                    "ok": ToJson::to_json(true),
                    "schema": ToJson::to_json(SCHEMA_V1),
                    "fitted_model": fitted.to_json_value(),
                    "history": ToJson::to_json(hist),
                    "audit": ToJson::to_json(cert),
                  }
              }
          }
        (@hmm.Gmm(m), @hmm.ContinuousObs(obs)) =>
          match m.fit(obs, lengths?=wl.lengths, options=wl.fit_options) {
            Err(e) => error_envelope(e)
            Ok((fitted, hist)) =>
              match fitted.audit(obs, lengths?=wl.lengths, history=hist) {
                Err(e) => error_envelope(e)
                Ok(cert) =>
                  {
                    "ok": ToJson::to_json(true),
                    "schema": ToJson::to_json(SCHEMA_V1),
                    "fitted_model": fitted.to_json_value(),
                    "history": ToJson::to_json(hist),
                    "audit": ToJson::to_json(cert),
                  }
              }
          }
        _ =>
          error_envelope(
            @hmm.JsonSchemaError("observations type does not match model_type"),
          )
      }
  }
  out.stringify()
}

///|
/// Generate deterministic synthetic samples from a workload's HMM model.
#export_name("sample_workload_json")
pub fn sample_workload_json(
  workload_text : String,
  n_samples : Int32,
  seed : Int32,
) -> String {
  let clean = strip_bom(workload_text)
  if seed < 0 {
    return error_envelope(@hmm.InvalidParameter("seed must be non-negative")).stringify()
  }
  let s_u64 = seed.to_uint64()
  let out : Json = match @hmm.HmmWorkload::from_json_string(clean) {
    Err(e) => error_envelope(e)
    Ok(wl) =>
      match wl.model {
        @hmm.Categorical(m) =>
          match m.sample(n_samples, seed=s_u64) {
            Err(e) => error_envelope(e)
            Ok((obs, states)) =>
              {
                "ok": ToJson::to_json(true),
                "schema": ToJson::to_json(SCHEMA_V1),
                "observations": ToJson::to_json(obs),
                "states": ToJson::to_json(states),
              }
          }
        @hmm.Gaussian(m) =>
          match m.sample(n_samples, seed=s_u64) {
            Err(e) => error_envelope(e)
            Ok((obs, states)) =>
              {
                "ok": ToJson::to_json(true),
                "schema": ToJson::to_json(SCHEMA_V1),
                "observations": ToJson::to_json(obs),
                "states": ToJson::to_json(states),
              }
          }
        @hmm.Poisson(m) =>
          match m.sample(n_samples, seed=s_u64) {
            Err(e) => error_envelope(e)
            Ok((obs, states)) =>
              {
                "ok": ToJson::to_json(true),
                "schema": ToJson::to_json(SCHEMA_V1),
                "observations": ToJson::to_json(obs),
                "states": ToJson::to_json(states),
              }
          }
        @hmm.Gmm(m) =>
          match m.sample(n_samples, seed=s_u64) {
            Err(e) => error_envelope(e)
            Ok((obs, states)) =>
              {
                "ok": ToJson::to_json(true),
                "schema": ToJson::to_json(SCHEMA_V1),
                "observations": ToJson::to_json(obs),
                "states": ToJson::to_json(states),
              }
          }
      }
  }
  out.stringify()
}

///|
/// Run independent probability-conservation and SPD audit on a workload.
#export_name("audit_workload_json")
pub fn audit_workload_json(workload_text : String) -> String {
  let clean = strip_bom(workload_text)
  let out : Json = match @hmm.HmmWorkload::from_json_string(clean) {
    Err(e) => error_envelope(e)
    Ok(wl) => {
      let cert_res = match (wl.model, wl.observations) {
        (@hmm.Categorical(m), @hmm.CategoricalObs(obs)) =>
          m.audit(obs, lengths?=wl.lengths)
        (@hmm.Gaussian(m), @hmm.ContinuousObs(obs)) =>
          m.audit(obs, lengths?=wl.lengths)
        (@hmm.Poisson(m), @hmm.CountObs(obs)) =>
          m.audit(obs, lengths?=wl.lengths)
        (@hmm.Gmm(m), @hmm.ContinuousObs(obs)) =>
          m.audit(obs, lengths?=wl.lengths)
        _ =>
          Err(
            @hmm.JsonSchemaError("observations type does not match model_type"),
          )
      }
      match cert_res {
        Err(e) => error_envelope(e)
        Ok(cert) =>
          {
            "ok": ToJson::to_json(true),
            "schema": ToJson::to_json(SCHEMA_V1),
            "audit": ToJson::to_json(cert),
          }
      }
    }
  }
  out.stringify()
}

///|
fn parse_criterion(
  s : String,
) -> Result[@hmm.ModelSelectionCriterion, @hmm.HmmError] {
  match s {
    "" | "bic" | "Bic" | "BIC" => Ok(@hmm.Bic)
    "aic" | "Aic" | "AIC" => Ok(@hmm.Aic)
    _ =>
      Err(
        @hmm.InvalidParameter(
          "unknown criterion '" + s + "' (expected aic|bic)",
        ),
      )
  }
}

///|
/// Sweep hidden state counts [min_states, max_states] via deterministic multi-restart EM
/// and select the audit-certified model minimizing AIC or BIC.
#export_name("select_workload_json")
pub fn select_workload_json(
  workload_text : String,
  min_states : Int32,
  max_states : Int32,
  criterion_str : String,
  n_restarts : Int32,
) -> String {
  let clean = strip_bom(workload_text)
  let out : Json = match @hmm.HmmWorkload::from_json_string(clean) {
    Err(e) => error_envelope(e)
    Ok(wl) =>
      match parse_criterion(criterion_str) {
        Err(e) => error_envelope(e)
        Ok(criterion) =>
          match (wl.model, wl.observations) {
            (@hmm.Categorical(m), @hmm.CategoricalObs(obs)) => {
              let opts : @hmm.FitOptions = {
                ..wl.fit_options,
                params: "ste",
                init_params: "ste",
              }
              match
                @hmm.select_best_categorical(
                  obs,
                  m.n_features,
                  min_components=min_states,
                  max_components=max_states,
                  criterion~,
                  lengths?=wl.lengths,
                  n_restarts~,
                  emissionprob_prior=m.emissionprob_prior,
                  min_prob=m.min_prob.max(1.0e-6),
                  options=opts,
                ) {
                Err(e) => error_envelope(e)
                Ok((best, hist, report)) =>
                  match best.audit(obs, lengths?=wl.lengths, history=hist) {
                    Err(e) => error_envelope(e)
                    Ok(cert) =>
                      {
                        "ok": ToJson::to_json(true),
                        "schema": ToJson::to_json(SCHEMA_V1),
                        "report": ToJson::to_json(report),
                        "best_model": best.to_json_value(),
                        "history": ToJson::to_json(hist),
                        "audit": ToJson::to_json(cert),
                      }
                  }
              }
            }
            (@hmm.Gaussian(m), @hmm.ContinuousObs(obs)) => {
              let opts : @hmm.FitOptions = {
                ..wl.fit_options,
                params: "stmc",
                init_params: "stmc",
              }
              match
                @hmm.select_best_gaussian(
                  obs,
                  covariance_type=m.covariance_type,
                  min_components=min_states,
                  max_components=max_states,
                  criterion~,
                  lengths?=wl.lengths,
                  n_restarts~,
                  min_covar=m.min_covar,
                  options=opts,
                ) {
                Err(e) => error_envelope(e)
                Ok((best, hist, report)) =>
                  match best.audit(obs, lengths?=wl.lengths, history=hist) {
                    Err(e) => error_envelope(e)
                    Ok(cert) =>
                      {
                        "ok": ToJson::to_json(true),
                        "schema": ToJson::to_json(SCHEMA_V1),
                        "report": ToJson::to_json(report),
                        "best_model": best.to_json_value(),
                        "history": ToJson::to_json(hist),
                        "audit": ToJson::to_json(cert),
                      }
                  }
              }
            }
            (@hmm.Poisson(m), @hmm.CountObs(obs)) => {
              let opts : @hmm.FitOptions = {
                ..wl.fit_options,
                params: "stl",
                init_params: "stl",
              }
              match
                @hmm.select_best_poisson(
                  obs,
                  min_components=min_states,
                  max_components=max_states,
                  criterion~,
                  lengths?=wl.lengths,
                  n_restarts~,
                  lambdas_prior=m.lambdas_prior,
                  lambdas_weight=m.lambdas_weight,
                  min_lambda=m.min_lambda,
                  options=opts,
                ) {
                Err(e) => error_envelope(e)
                Ok((best, hist, report)) =>
                  match best.audit(obs, lengths?=wl.lengths, history=hist) {
                    Err(e) => error_envelope(e)
                    Ok(cert) =>
                      {
                        "ok": ToJson::to_json(true),
                        "schema": ToJson::to_json(SCHEMA_V1),
                        "report": ToJson::to_json(report),
                        "best_model": best.to_json_value(),
                        "history": ToJson::to_json(hist),
                        "audit": ToJson::to_json(cert),
                      }
                  }
              }
            }
            (@hmm.Gmm(m), @hmm.ContinuousObs(obs)) => {
              let opts : @hmm.FitOptions = {
                ..wl.fit_options,
                params: "stmcw",
                init_params: "stmcw",
              }
              match
                @hmm.select_best_gmm(
                  obs,
                  n_mix=m.n_mix,
                  covariance_type=m.covariance_type,
                  min_components=min_states,
                  max_components=max_states,
                  criterion~,
                  lengths?=wl.lengths,
                  n_restarts~,
                  min_covar=m.min_covar,
                  weights_prior=m.weights_prior,
                  options=opts,
                ) {
                Err(e) => error_envelope(e)
                Ok((best, hist, report)) =>
                  match best.audit(obs, lengths?=wl.lengths, history=hist) {
                    Err(e) => error_envelope(e)
                    Ok(cert) =>
                      {
                        "ok": ToJson::to_json(true),
                        "schema": ToJson::to_json(SCHEMA_V1),
                        "report": ToJson::to_json(report),
                        "best_model": best.to_json_value(),
                        "history": ToJson::to_json(hist),
                        "audit": ToJson::to_json(cert),
                      }
                  }
              }
            }
            _ =>
              error_envelope(
                @hmm.JsonSchemaError(
                  "observations type does not match model_type",
                ),
              )
          }
      }
  }
  out.stringify()
}

///|
fn render_svg_checked(
  wl : @hmm.HmmWorkload,
  dec_res : Result[@hmm.DecodeResult, @hmm.HmmError],
  cert_res : Result[@hmm.HmmAuditCertificate, @hmm.HmmError],
  fit_history? : @hmm.FitHistory,
) -> String {
  match (dec_res, cert_res) {
    (Ok(dec), Ok(cert)) =>
      @hmm.render_workload_svg(wl, dec.states, fit_history?, audit=cert)
    (Err(e), _) | (_, Err(e)) => error_envelope(e).stringify()
  }
}

///|
/// Render a standalone 3-panel SVG dashboard for a workload (optionally fitting first).
#export_name("render_svg_from_workload")
pub fn render_svg_from_workload(
  workload_text : String,
  run_fit : Bool,
) -> String {
  let clean = strip_bom(workload_text)
  match @hmm.HmmWorkload::from_json_string(clean) {
    Err(e) => error_envelope(e).stringify()
    Ok(wl) =>
      match (wl.model, wl.observations) {
        (@hmm.Categorical(m), @hmm.CategoricalObs(obs)) =>
          if run_fit {
            match m.fit(obs, lengths?=wl.lengths, options=wl.fit_options) {
              Err(e) => error_envelope(e).stringify()
              Ok((fitted, hist)) => {
                let wl2 = { ..wl, model: @hmm.Categorical(fitted), }
                render_svg_checked(
                  wl2,
                  fitted.decode(
                    obs,
                    lengths?=wl.lengths,
                    algorithm=wl.algorithm,
                  ),
                  fitted.audit(obs, lengths?=wl.lengths, history=hist),
                  fit_history=hist,
                )
              }
            }
          } else {
            render_svg_checked(
              wl,
              m.decode(obs, lengths?=wl.lengths, algorithm=wl.algorithm),
              m.audit(obs, lengths?=wl.lengths),
            )
          }
        (@hmm.Gaussian(m), @hmm.ContinuousObs(obs)) =>
          if run_fit {
            match m.fit(obs, lengths?=wl.lengths, options=wl.fit_options) {
              Err(e) => error_envelope(e).stringify()
              Ok((fitted, hist)) => {
                let wl2 = { ..wl, model: @hmm.Gaussian(fitted), }
                render_svg_checked(
                  wl2,
                  fitted.decode(
                    obs,
                    lengths?=wl.lengths,
                    algorithm=wl.algorithm,
                  ),
                  fitted.audit(obs, lengths?=wl.lengths, history=hist),
                  fit_history=hist,
                )
              }
            }
          } else {
            render_svg_checked(
              wl,
              m.decode(obs, lengths?=wl.lengths, algorithm=wl.algorithm),
              m.audit(obs, lengths?=wl.lengths),
            )
          }
        (@hmm.Poisson(m), @hmm.CountObs(obs)) =>
          if run_fit {
            match m.fit(obs, lengths?=wl.lengths, options=wl.fit_options) {
              Err(e) => error_envelope(e).stringify()
              Ok((fitted, hist)) => {
                let wl2 = { ..wl, model: @hmm.Poisson(fitted), }
                render_svg_checked(
                  wl2,
                  fitted.decode(
                    obs,
                    lengths?=wl.lengths,
                    algorithm=wl.algorithm,
                  ),
                  fitted.audit(obs, lengths?=wl.lengths, history=hist),
                  fit_history=hist,
                )
              }
            }
          } else {
            render_svg_checked(
              wl,
              m.decode(obs, lengths?=wl.lengths, algorithm=wl.algorithm),
              m.audit(obs, lengths?=wl.lengths),
            )
          }
        (@hmm.Gmm(m), @hmm.ContinuousObs(obs)) =>
          if run_fit {
            match m.fit(obs, lengths?=wl.lengths, options=wl.fit_options) {
              Err(e) => error_envelope(e).stringify()
              Ok((fitted, hist)) => {
                let wl2 = { ..wl, model: @hmm.Gmm(fitted), }
                render_svg_checked(
                  wl2,
                  fitted.decode(
                    obs,
                    lengths?=wl.lengths,
                    algorithm=wl.algorithm,
                  ),
                  fitted.audit(obs, lengths?=wl.lengths, history=hist),
                  fit_history=hist,
                )
              }
            }
          } else {
            render_svg_checked(
              wl,
              m.decode(obs, lengths?=wl.lengths, algorithm=wl.algorithm),
              m.audit(obs, lengths?=wl.lengths),
            )
          }
        _ =>
          error_envelope(
            @hmm.JsonSchemaError("observations type does not match model_type"),
          ).stringify()
      }
  }
}

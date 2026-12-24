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
              {
                "ok": ToJson::to_json(true),
                "schema": ToJson::to_json(SCHEMA_V1),
                "log_prob": ToJson::to_json(ss.log_prob),
                "posteriors": ToJson::to_json(ss.posteriors),
                "aic": ToJson::to_json(m.aic(obs, lengths?=wl.lengths).unwrap()),
                "bic": ToJson::to_json(m.bic(obs, lengths?=wl.lengths).unwrap()),
                "stationary_distribution": ToJson::to_json(
                  m.stationary_distribution().unwrap(),
                ),
              }
          }
        (@hmm.Gaussian(m), @hmm.ContinuousObs(obs)) =>
          match m.score_samples(obs, lengths?=wl.lengths) {
            Err(e) => error_envelope(e)
            Ok(ss) =>
              {
                "ok": ToJson::to_json(true),
                "schema": ToJson::to_json(SCHEMA_V1),
                "log_prob": ToJson::to_json(ss.log_prob),
                "posteriors": ToJson::to_json(ss.posteriors),
                "aic": ToJson::to_json(m.aic(obs, lengths?=wl.lengths).unwrap()),
                "bic": ToJson::to_json(m.bic(obs, lengths?=wl.lengths).unwrap()),
                "stationary_distribution": ToJson::to_json(
                  m.stationary_distribution().unwrap(),
                ),
              }
          }
        (@hmm.Poisson(m), @hmm.CountObs(obs)) =>
          match m.score_samples(obs, lengths?=wl.lengths) {
            Err(e) => error_envelope(e)
            Ok(ss) =>
              {
                "ok": ToJson::to_json(true),
                "schema": ToJson::to_json(SCHEMA_V1),
                "log_prob": ToJson::to_json(ss.log_prob),
                "posteriors": ToJson::to_json(ss.posteriors),
                "aic": ToJson::to_json(m.aic(obs, lengths?=wl.lengths).unwrap()),
                "bic": ToJson::to_json(m.bic(obs, lengths?=wl.lengths).unwrap()),
                "stationary_distribution": ToJson::to_json(
                  m.stationary_distribution().unwrap(),
                ),
              }
          }
        (@hmm.Gmm(m), @hmm.ContinuousObs(obs)) =>
          match m.score_samples(obs, lengths?=wl.lengths) {
            Err(e) => error_envelope(e)
            Ok(ss) =>
              {
                "ok": ToJson::to_json(true),
                "schema": ToJson::to_json(SCHEMA_V1),
                "log_prob": ToJson::to_json(ss.log_prob),
                "posteriors": ToJson::to_json(ss.posteriors),
                "aic": ToJson::to_json(m.aic(obs, lengths?=wl.lengths).unwrap()),
                "bic": ToJson::to_json(m.bic(obs, lengths?=wl.lengths).unwrap()),
                "stationary_distribution": ToJson::to_json(
                  m.stationary_distribution().unwrap(),
                ),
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
                let dec = fitted
                  .decode(obs, lengths?=wl.lengths, algorithm=wl.algorithm)
                  .unwrap()
                let cert = fitted
                  .audit(obs, lengths?=wl.lengths, history=hist)
                  .unwrap()
                let wl2 = { ..wl, model: @hmm.Categorical(fitted), }
                @hmm.render_workload_svg(
                  wl2,
                  dec.states,
                  fit_history=hist,
                  audit=cert,
                )
              }
            }
          } else {
            match m.decode(obs, lengths?=wl.lengths, algorithm=wl.algorithm) {
              Err(e) => error_envelope(e).stringify()
              Ok(dec) => {
                let cert = m.audit(obs, lengths?=wl.lengths).unwrap()
                @hmm.render_workload_svg(wl, dec.states, audit=cert)
              }
            }
          }
        (@hmm.Gaussian(m), @hmm.ContinuousObs(obs)) =>
          if run_fit {
            match m.fit(obs, lengths?=wl.lengths, options=wl.fit_options) {
              Err(e) => error_envelope(e).stringify()
              Ok((fitted, hist)) => {
                let dec = fitted
                  .decode(obs, lengths?=wl.lengths, algorithm=wl.algorithm)
                  .unwrap()
                let cert = fitted
                  .audit(obs, lengths?=wl.lengths, history=hist)
                  .unwrap()
                let wl2 = { ..wl, model: @hmm.Gaussian(fitted), }
                @hmm.render_workload_svg(
                  wl2,
                  dec.states,
                  fit_history=hist,
                  audit=cert,
                )
              }
            }
          } else {
            match m.decode(obs, lengths?=wl.lengths, algorithm=wl.algorithm) {
              Err(e) => error_envelope(e).stringify()
              Ok(dec) => {
                let cert = m.audit(obs, lengths?=wl.lengths).unwrap()
                @hmm.render_workload_svg(wl, dec.states, audit=cert)
              }
            }
          }
        (@hmm.Poisson(m), @hmm.CountObs(obs)) =>
          if run_fit {
            match m.fit(obs, lengths?=wl.lengths, options=wl.fit_options) {
              Err(e) => error_envelope(e).stringify()
              Ok((fitted, hist)) => {
                let dec = fitted
                  .decode(obs, lengths?=wl.lengths, algorithm=wl.algorithm)
                  .unwrap()
                let cert = fitted
                  .audit(obs, lengths?=wl.lengths, history=hist)
                  .unwrap()
                let wl2 = { ..wl, model: @hmm.Poisson(fitted), }
                @hmm.render_workload_svg(
                  wl2,
                  dec.states,
                  fit_history=hist,
                  audit=cert,
                )
              }
            }
          } else {
            match m.decode(obs, lengths?=wl.lengths, algorithm=wl.algorithm) {
              Err(e) => error_envelope(e).stringify()
              Ok(dec) => {
                let cert = m.audit(obs, lengths?=wl.lengths).unwrap()
                @hmm.render_workload_svg(wl, dec.states, audit=cert)
              }
            }
          }
        (@hmm.Gmm(m), @hmm.ContinuousObs(obs)) =>
          if run_fit {
            match m.fit(obs, lengths?=wl.lengths, options=wl.fit_options) {
              Err(e) => error_envelope(e).stringify()
              Ok((fitted, hist)) => {
                let dec = fitted
                  .decode(obs, lengths?=wl.lengths, algorithm=wl.algorithm)
                  .unwrap()
                let cert = fitted
                  .audit(obs, lengths?=wl.lengths, history=hist)
                  .unwrap()
                let wl2 = { ..wl, model: @hmm.Gmm(fitted), }
                @hmm.render_workload_svg(
                  wl2,
                  dec.states,
                  fit_history=hist,
                  audit=cert,
                )
              }
            }
          } else {
            match m.decode(obs, lengths?=wl.lengths, algorithm=wl.algorithm) {
              Err(e) => error_envelope(e).stringify()
              Ok(dec) => {
                let cert = m.audit(obs, lengths?=wl.lengths).unwrap()
                @hmm.render_workload_svg(wl, dec.states, audit=cert)
              }
            }
          }
        _ =>
          error_envelope(
            @hmm.JsonSchemaError("observations type does not match model_type"),
          ).stringify()
      }
  }
}

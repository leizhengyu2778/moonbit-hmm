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
/// Fit the 3-regime 2D Financial Market Switching `GaussianHMM`, decode hidden regimes
/// via Viterbi, verify conservation via `HmmAuditCertificate`, and emit a standalone
/// 3-panel SVG dashboard (transition graph + EM convergence curve + decoded state ribbon).
fn run() -> Unit raise RunError {
  let (_, obs, _) = @hmm.benchmark_market_regimes(n_samples=160, seed=2026UL)
  let tpl = ok_or_raise(
    @hmm.GaussianHMM::uniform(3, 2, covariance_type=@hmm.Full),
  )
  let (fitted, hist) = ok_or_raise(
    tpl.fit(
      obs,
      options=@hmm.FitOptions::default(
        n_iter=50,
        tol=1.0e-5,
        params="stmc",
        init_params="stmc",
        seed=77UL,
      ),
    ),
  )
  let dec = ok_or_raise(fitted.decode(obs))
  let cert = ok_or_raise(fitted.audit(obs, history=hist))
  let sig = Array::makei(obs.length(), fn(i) { obs[i][0] })
  let svg = @hmm.render_hmm_svg(
    "Multi-Regime Market Switching (GaussianHMM Full, T=160)",
    fitted.startprob,
    fitted.transmat,
    sig,
    dec.states,
    state_labels=["Regime 0", "Regime 1", "Regime 2"],
    fit_history=hist,
    audit=cert,
  )
  println(svg)
}

///|
fn main {
  run() catch {
    RunError(msg) => println("ERROR: " + msg)
  }
}

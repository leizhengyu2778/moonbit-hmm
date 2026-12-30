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
/// Standalone external consumer verifying the public `leizhengyu2778/hmm` API across
/// JS, Wasm-GC, and Native backends inside an isolated `moon work` workspace.
fn run() -> Unit raise RunError {
  // 1. CategoricalHMM round-trip, EM fit, Viterbi & MAP, and Audit
  let (casino, c_obs, _) = @hmm.benchmark_casino(n_samples=80, seed=42UL)
  let c_rt = ok_or_raise(
    @hmm.CategoricalHMM::from_json_string(casino.to_json_string()),
  )
  let c_ll = ok_or_raise(c_rt.score(c_obs))
  let c_vit = ok_or_raise(c_rt.decode(c_obs, algorithm=@hmm.Viterbi))
  let c_map = ok_or_raise(c_rt.decode(c_obs, algorithm=@hmm.Map))
  let (c_fit, c_hist) = ok_or_raise(
    c_rt.fit(
      c_obs,
      options=@hmm.FitOptions::default(n_iter=20, tol=1.0e-5, params="ste"),
    ),
  )
  let c_filt = ok_or_raise(c_fit.filter_proba(c_obs))
  let c_cert = ok_or_raise(c_fit.audit(c_obs, history=c_hist))

  // 2. GaussianHMM Full covariance fit & audit
  let (mkt, g_obs, _) = @hmm.benchmark_market_regimes(n_samples=100, seed=7UL)
  let g_tpl = ok_or_raise(
    @hmm.GaussianHMM::uniform(3, 2, covariance_type=@hmm.Full),
  )
  let (g_fit, g_hist) = ok_or_raise(
    g_tpl.fit(
      g_obs,
      options=@hmm.FitOptions::default(
        n_iter=25,
        tol=1.0e-5,
        params="stmc",
        init_params="stmc",
        seed=11UL,
      ),
    ),
  )
  let g_cert = ok_or_raise(g_fit.audit(g_obs, history=g_hist))

  // 3. PoissonHMM fit & audit
  let (_, p_obs, _) = @hmm.benchmark_sensor_counts(n_samples=90, seed=19UL)
  let p_tpl = ok_or_raise(@hmm.PoissonHMM::uniform(3, 2))
  let (p_fit, p_hist) = ok_or_raise(
    p_tpl.fit(
      p_obs,
      options=@hmm.FitOptions::default(
        n_iter=25,
        tol=1.0e-5,
        params="stl",
        init_params="stl",
        seed=23UL,
      ),
    ),
  )
  let p_cert = ok_or_raise(p_fit.audit(p_obs, history=p_hist))

  // 4. GMMHMM Full covariance fit & audit
  let (_, m_obs, _) = @hmm.benchmark_bimodal_gmm(n_samples=90, seed=31UL)
  let m_tpl = ok_or_raise(
    @hmm.GMMHMM::uniform(2, 2, 2, covariance_type=@hmm.Full),
  )
  let (m_fit, m_hist) = ok_or_raise(
    m_tpl.fit(
      m_obs,
      options=@hmm.FitOptions::default(
        n_iter=20,
        tol=1.0e-5,
        params="stmcw",
        init_params="stmcw",
        seed=37UL,
      ),
    ),
  )
  let m_cert = ok_or_raise(m_fit.audit(m_obs, history=m_hist))

  // 5. Offline SVG dashboard generation
  let g_dec = ok_or_raise(mkt.decode(g_obs))
  let wl = ok_or_raise(@hmm.load_benchmark("market_regimes"))
  let svg = @hmm.render_workload_svg(
    wl,
    g_dec.states,
    fit_history=g_hist,
    audit=g_cert,
  )

  let ok = c_cert.certified &&
    c_filt.length() == 80 &&
    g_cert.certified &&
    p_cert.certified &&
    m_cert.certified &&
    svg.has_prefix("<svg ")

  let out : Json = {
    "ok": ToJson::to_json(ok),
    "categorical_ll": ToJson::to_json(c_ll),
    "categorical_viterbi_len": ToJson::to_json(c_vit.states.length()),
    "categorical_map_len": ToJson::to_json(c_map.states.length()),
    "categorical_certified": ToJson::to_json(c_cert.certified),
    "gaussian_ll": ToJson::to_json(g_cert.log_likelihood),
    "gaussian_certified": ToJson::to_json(g_cert.certified),
    "poisson_ll": ToJson::to_json(p_cert.log_likelihood),
    "poisson_certified": ToJson::to_json(p_cert.certified),
    "gmm_ll": ToJson::to_json(m_cert.log_likelihood),
    "gmm_certified": ToJson::to_json(m_cert.certified),
    "svg_bytes": ToJson::to_json(svg.length()),
  }
  println(out.stringify())
}

///|
fn main {
  try {
    run()
  } catch {
    RunError(msg) => println("ERROR: " + msg)
  }
}

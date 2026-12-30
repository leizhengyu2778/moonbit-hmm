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
/// Runnable engineering demonstration of all four HMM families in `leizhengyu2778/hmm`:
/// CategoricalHMM (Dishonest Casino), GaussianHMM (3-Regime Market Switching),
/// PoissonHMM (Server Count Bursts), and GMMHMM (Bimodal Sensor Telemetry).
fn run() -> Unit raise RunError {
  println(
    "=== MoonBit HMM (leizhengyu2778/hmm) — Pure MoonBit 1.0 Port of hmmlearn ===",
  )

  // 1. Classic Occasionally Dishonest Casino (CategoricalHMM)
  let (casino, casino_obs, casino_truth) = @hmm.benchmark_casino(n_samples=160)
  let casino_tpl = ok_or_raise(
    @hmm.CategoricalHMM::uniform(2, 6, min_prob=1.0e-6),
  )
  let (casino_fit, casino_hist) = ok_or_raise(
    casino_tpl.fit(
      casino_obs,
      options=@hmm.FitOptions::default(
        n_iter=60,
        tol=1.0e-6,
        params="ste",
        init_params="ste",
        seed=42UL,
      ),
    ),
  )
  let casino_dec = ok_or_raise(casino.decode(casino_obs))
  let mut casino_acc = 0
  for i in 0..<casino_obs.length() {
    if casino_dec.states[i] == casino_truth[i] {
      casino_acc += 1
    }
  }
  let casino_cert = ok_or_raise(
    casino_fit.audit(casino_obs, history=casino_hist),
  )
  println(
    "[1] CategoricalHMM (Casino, T=160): viterbi_acc=" +
    casino_acc.to_string() +
    "/160, EM_iters=" +
    casino_hist.iterations.to_string() +
    ", LL=" +
    casino_cert.log_likelihood.to_string() +
    ", certified=" +
    casino_cert.certified.to_string(),
  )

  // 2. Multi-Regime Financial Switching (GaussianHMM, Full Covariance)
  let (mkt, mkt_obs, mkt_truth) = @hmm.benchmark_market_regimes(n_samples=180)
  let mkt_tpl = ok_or_raise(
    @hmm.GaussianHMM::uniform(3, 2, covariance_type=@hmm.Full),
  )
  let (mkt_fit, mkt_hist) = ok_or_raise(
    mkt_tpl.fit(
      mkt_obs,
      options=@hmm.FitOptions::default(
        n_iter=60,
        tol=1.0e-5,
        params="stmc",
        init_params="stmc",
        seed=77UL,
      ),
    ),
  )
  let mkt_dec = ok_or_raise(mkt.decode(mkt_obs))
  let mut mkt_acc = 0
  for i in 0..<mkt_obs.length() {
    if mkt_dec.states[i] == mkt_truth[i] {
      mkt_acc += 1
    }
  }
  let mkt_cert = ok_or_raise(mkt_fit.audit(mkt_obs, history=mkt_hist))
  println(
    "[2] GaussianHMM Full (Market Regimes, T=180, D=2): viterbi_acc=" +
    mkt_acc.to_string() +
    "/180, EM_iters=" +
    mkt_hist.iterations.to_string() +
    ", LL=" +
    mkt_cert.log_likelihood.to_string() +
    ", spd_ok=" +
    mkt_cert.covariance_spd_ok.to_string() +
    ", certified=" +
    mkt_cert.certified.to_string(),
  )

  // 3. Server Traffic & Error Count Bursts (PoissonHMM)
  let (poi, poi_obs, poi_truth) = @hmm.benchmark_sensor_counts(n_samples=150)
  let poi_tpl = ok_or_raise(@hmm.PoissonHMM::uniform(3, 2))
  let (poi_fit, poi_hist) = ok_or_raise(
    poi_tpl.fit(
      poi_obs,
      options=@hmm.FitOptions::default(
        n_iter=60,
        tol=1.0e-5,
        params="stl",
        init_params="stl",
        seed=99UL,
      ),
    ),
  )
  let poi_dec = ok_or_raise(poi.decode(poi_obs))
  let mut poi_acc = 0
  for i in 0..<poi_obs.length() {
    if poi_dec.states[i] == poi_truth[i] {
      poi_acc += 1
    }
  }
  let poi_cert = ok_or_raise(poi_fit.audit(poi_obs, history=poi_hist))
  println(
    "[3] PoissonHMM (Server Counts, T=150, D=2): viterbi_acc=" +
    poi_acc.to_string() +
    "/150, EM_iters=" +
    poi_hist.iterations.to_string() +
    ", LL=" +
    poi_cert.log_likelihood.to_string() +
    ", certified=" +
    poi_cert.certified.to_string(),
  )

  // 4. Bimodal Sensor Telemetry (GMMHMM, Full Covariance, M=2)
  let (gmm, gmm_obs, gmm_truth) = @hmm.benchmark_bimodal_gmm(n_samples=160)
  let gmm_tpl = ok_or_raise(
    @hmm.GMMHMM::uniform(2, 2, 2, covariance_type=@hmm.Full),
  )
  let (gmm_fit, gmm_hist) = ok_or_raise(
    gmm_tpl.fit(
      gmm_obs,
      options=@hmm.FitOptions::default(
        n_iter=40,
        tol=1.0e-5,
        params="stmcw",
        init_params="stmcw",
        seed=123UL,
      ),
    ),
  )
  let gmm_dec = ok_or_raise(gmm.decode(gmm_obs))
  let mut gmm_acc = 0
  for i in 0..<gmm_obs.length() {
    if gmm_dec.states[i] == gmm_truth[i] {
      gmm_acc += 1
    }
  }
  let gmm_cert = ok_or_raise(gmm_fit.audit(gmm_obs, history=gmm_hist))
  println(
    "[4] GMMHMM Full (Bimodal Telemetry, T=160, M=2, D=2): viterbi_acc=" +
    gmm_acc.to_string() +
    "/160, EM_iters=" +
    gmm_hist.iterations.to_string() +
    ", LL=" +
    gmm_cert.log_likelihood.to_string() +
    ", certified=" +
    gmm_cert.certified.to_string(),
  )

  // 5. Real-World Public-Domain USGS Major Earthquakes 1900-2006 (PoissonHMM Model Selection)
  let (usgs_init, usgs_obs) = @hmm.benchmark_usgs_earthquakes()
  let usgs_1s = ok_or_raise(@hmm.PoissonHMM::uniform(1, 1))
  let (usgs_fit1, _) = ok_or_raise(
    usgs_1s.fit(
      usgs_obs,
      options=@hmm.FitOptions::default(
        n_iter=40,
        tol=1.0e-6,
        params="stl",
        init_params="stl",
      ),
    ),
  )
  let bic1 = ok_or_raise(usgs_fit1.bic(usgs_obs))
  let (usgs_fit3, usgs_hist3) = ok_or_raise(
    usgs_init.fit(
      usgs_obs,
      options=@hmm.FitOptions::default(n_iter=80, tol=1.0e-6, params="stl"),
    ),
  )
  let usgs_cert = ok_or_raise(usgs_fit3.audit(usgs_obs, history=usgs_hist3))
  println(
    "[5] USGS Earthquakes 1900-2006 (PoissonHMM, T=107): BIC(N=1)=" +
    bic1.to_string() +
    " -> BIC(N=3)=" +
    usgs_cert.bic.to_string() +
    ", LL=" +
    usgs_cert.log_likelihood.to_string() +
    ", certified=" +
    usgs_cert.certified.to_string(),
  )

  // 6. Real-World Yellowstone Old Faithful Geyser (GaussianHMM Full, T=272, Härdle 1991)
  let (of_init, of_obs) = @hmm.benchmark_old_faithful()
  let (_, _, of_sel) = ok_or_raise(
    @hmm.select_best_gaussian(
      of_obs,
      covariance_type=@hmm.Full,
      min_components=1,
      max_components=3,
      criterion=@hmm.Bic,
      n_restarts=3,
      options=@hmm.FitOptions::default(
        n_iter=60,
        tol=1.0e-6,
        params="stmc",
        init_params="stmc",
        seed=42UL,
      ),
    ),
  )
  let (of_fit2, of_hist2) = ok_or_raise(
    of_init.fit(
      of_obs,
      options=@hmm.FitOptions::default(n_iter=80, tol=1.0e-6, params="stmc"),
    ),
  )
  let of_cert = ok_or_raise(of_fit2.audit(of_obs, history=of_hist2))
  let short_idx = if of_fit2.means[0][0] < of_fit2.means[1][0] { 0 } else { 1 }
  let long_idx = 1 - short_idx
  let p_short_to_long = of_fit2.transmat[short_idx][long_idx]
  println(
    "[6] Old Faithful Geyser (GaussianHMM Full, T=272): BIC(N=1)=" +
    of_sel.candidates[0].bic.to_string() +
    " -> BIC(N=2)=" +
    of_cert.bic.to_string() +
    " (best_N=" +
    of_sel.best_n_components.to_string() +
    "), P(Long|Short)=" +
    p_short_to_long.to_string() +
    ", certified=" +
    of_cert.certified.to_string(),
  )
}

///|
fn main {
  run() catch {
    RunError(msg) => println("ERROR: " + msg)
  }
}

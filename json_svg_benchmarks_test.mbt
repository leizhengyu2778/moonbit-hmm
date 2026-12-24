///|
fn assert_close_jsb(
  actual : Double,
  expected : Double,
  tol : Double,
) -> Unit raise {
  let diff = (actual - expected).abs()
  if diff > tol || actual.is_nan() {
    fail(
      "expected " +
      expected.to_string() +
      " +/- " +
      tol.to_string() +
      ", got " +
      actual.to_string(),
    )
  }
}

///|
test "json round-trip for all 4 hmm models and unified workload" {
  // 1. CategoricalHMM
  let (cat, cat_obs, _) = @hmm.benchmark_casino(n_samples=40)
  let cat_rt = @hmm.CategoricalHMM::from_json_string(cat.to_json_string()).unwrap()
  assert_close_jsb(
    cat.score(cat_obs).unwrap(),
    cat_rt.score(cat_obs).unwrap(),
    1.0e-12,
  )
  assert_eq(cat.predict(cat_obs).unwrap(), cat_rt.predict(cat_obs).unwrap())

  // 2. GaussianHMM (all 4 covariance types)
  let (g_full, g_obs, _) = @hmm.benchmark_market_regimes(n_samples=40)
  let g_full_rt = @hmm.GaussianHMM::from_json_string(g_full.to_json_string()).unwrap()
  assert_close_jsb(
    g_full.score(g_obs).unwrap(),
    g_full_rt.score(g_obs).unwrap(),
    1.0e-12,
  )
  for ct in [@hmm.Spherical, @hmm.Diag, @hmm.Tied] {
    let u = @hmm.GaussianHMM::uniform(2, 2, covariance_type=ct).unwrap()
    let rt = @hmm.GaussianHMM::from_json_string(u.to_json_string()).unwrap()
    assert_eq(rt.covariance_type, ct)
  }

  // 3. PoissonHMM
  let (poi, poi_obs, _) = @hmm.benchmark_sensor_counts(n_samples=40)
  let poi_rt = @hmm.PoissonHMM::from_json_string(poi.to_json_string()).unwrap()
  assert_close_jsb(
    poi.score(poi_obs).unwrap(),
    poi_rt.score(poi_obs).unwrap(),
    1.0e-12,
  )

  // 4. GMMHMM (all 4 covariance types)
  let (gmm, gmm_obs, _) = @hmm.benchmark_bimodal_gmm(n_samples=40)
  let gmm_rt = @hmm.GMMHMM::from_json_string(gmm.to_json_string()).unwrap()
  assert_close_jsb(
    gmm.score(gmm_obs).unwrap(),
    gmm_rt.score(gmm_obs).unwrap(),
    1.0e-12,
  )
  for ct in [@hmm.Spherical, @hmm.Diag, @hmm.Tied] {
    let u = @hmm.GMMHMM::uniform(2, 2, 2, covariance_type=ct).unwrap()
    let rt = @hmm.GMMHMM::from_json_string(u.to_json_string()).unwrap()
    assert_eq(rt.covariance_type, ct)
  }

  // 5. All 5 built-in benchmarks round-trip cleanly as HmmWorkload JSON
  for
    name in [
      "casino", "weather", "market_regimes", "sensor_counts", "bimodal_gmm",
    ] {
    let wl = @hmm.load_benchmark(name).unwrap()
    let wl_rt = @hmm.HmmWorkload::from_json_string(wl.to_json_string()).unwrap()
    assert_eq(wl_rt.title, wl.title)
    assert_eq(wl_rt.state_labels, wl.state_labels)
  }
}

///|
test "json strict validation rejects syntax, duplicate keys, bad simplex, and non-spd covars" {
  // Malformed JSON
  assert_true(
    @hmm.CategoricalHMM::from_json_string("{bad") is Err(@hmm.JsonParseError(_)),
  )
  // Duplicate keys rejected
  let dup = "{\"model_type\":\"categorical\",\"startprob\":[0.5,0.5],\"startprob\":[0.5,0.5],\"transmat\":[[0.5,0.5],[0.5,0.5]],\"emissionprob\":[[0.5,0.5],[0.5,0.5]]}"
  assert_true(
    @hmm.CategoricalHMM::from_json_string(dup) is Err(@hmm.JsonParseError(_)),
  )
  // Wrong model_type rejected
  let wrong_kind = "{\"model_type\":\"gaussian\",\"startprob\":[1.0],\"transmat\":[[1.0]],\"emissionprob\":[[1.0]]}"
  assert_true(
    @hmm.CategoricalHMM::from_json_string(wrong_kind)
    is Err(@hmm.JsonSchemaError(_)),
  )
  // Unnormalized startprob rejected
  let bad_sp = "{\"model_type\":\"categorical\",\"startprob\":[0.7,0.7],\"transmat\":[[0.5,0.5],[0.5,0.5]],\"emissionprob\":[[0.5,0.5],[0.5,0.5]]}"
  assert_true(
    @hmm.CategoricalHMM::from_json_string(bad_sp)
    is Err(@hmm.InvalidProbability(_)),
  )
  // Non-SPD full covariance rejected
  let bad_cov = "{\"model_type\":\"gaussian\",\"covariance_type\":\"full\",\"startprob\":[1.0],\"transmat\":[[1.0]],\"means\":[[0.0,0.0]],\"covars\":[[[1.0,5.0],[5.0,1.0]]]}"
  assert_true(
    @hmm.GaussianHMM::from_json_string(bad_cov)
    is Err(@hmm.InvalidCovariance(_)),
  )
  // Non-integer count in Poisson workload rejected
  let bad_poi_wl = "{\"model\":{\"model_type\":\"poisson\",\"startprob\":[1.0],\"transmat\":[[1.0]],\"lambdas\":[[2.0]]},\"observations\":[[1.5]]}"
  assert_true(
    @hmm.HmmWorkload::from_json_string(bad_poi_wl)
    is Err(@hmm.JsonSchemaError(_)),
  )
}

///|
test "svg renderer generates valid 3-panel svg with xml escaping and em curve" {
  let (_, obs, _) = @hmm.benchmark_market_regimes(n_samples=60)
  let tpl = @hmm.GaussianHMM::uniform(3, 2, covariance_type=@hmm.Full).unwrap()
  let (fitted, hist) = tpl
    .fit(
      obs,
      options=@hmm.FitOptions::default(
        n_iter=20,
        tol=1.0e-5,
        params="stmc",
        init_params="stmc",
        seed=55UL,
      ),
    )
    .unwrap()
  let dec = fitted.decode(obs).unwrap()
  let cert = fitted.audit(obs, history=hist).unwrap()
  let wl : @hmm.HmmWorkload = {
    title: "Market <Bull & Crisis> \"Regimes\"",
    model: @hmm.Gaussian(fitted),
    observations: @hmm.ContinuousObs(obs),
    lengths: None,
    algorithm: @hmm.Viterbi,
    state_labels: ["Bull <1>", "Neutral & Flat", "Crisis"],
    fit_options: @hmm.FitOptions::default(params="stmc"),
  }
  let svg = @hmm.render_workload_svg(
    wl,
    dec.states,
    fit_history=hist,
    audit=cert,
  )
  assert_true(svg.has_prefix("<svg "))
  assert_true(svg.has_suffix("</svg>\n"))
  assert_true(svg.contains("AUDIT CERTIFIED"))
  assert_true(svg.contains("EM Log-Likelihood Convergence (Monotone)"))
  // Verify XML special chars were escaped
  assert_true(svg.contains("&lt;Bull &amp; Crisis&gt; &quot;Regimes&quot;"))
  assert_true(!svg.contains("<Bull"))

  // Also test fallback occupancy view (no fit_history)
  let svg_no_hist = @hmm.render_workload_svg(wl, dec.states, audit=cert)
  assert_true(svg_no_hist.contains("Decoded State Occupancy"))
}

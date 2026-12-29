///|
/// Unified enum wrapping any of the four HMM families for generic JSON/CLI/SVG workflows.
#derive(Debug, Eq, ToJson)
pub(all) enum HmmModel {
  Categorical(CategoricalHMM)
  Gaussian(GaussianHMM)
  Poisson(PoissonHMM)
  Gmm(GMMHMM)
}

///|
/// Observation payload matching the corresponding `HmmModel` variant.
#derive(Debug, Eq, ToJson)
pub(all) enum HmmObservations {
  CategoricalObs(Array[Int32])
  ContinuousObs(Array[Array[Double]])
  CountObs(Array[Array[Int32]])
}

///|
/// Complete JSON-serializable HMM workload (model + observations + optional settings).
#derive(Debug, Eq, ToJson)
pub(all) struct HmmWorkload {
  title : String
  model : HmmModel
  observations : HmmObservations
  lengths : Array[Int32]?
  algorithm : DecodeAlgorithm
  state_labels : Array[String]
  fit_options : FitOptions
}

///|
fn strip_optional_utf8_bom(text : String) -> String {
  if !text.is_empty() && text[0] == 0xFEFF {
    text.exact_view(start=1, end=text.length()).to_owned()
  } else {
    text
  }
}

///|
fn parse_json_strict(text : String) -> Result[Json, HmmError] {
  let clean = strip_optional_utf8_bom(text)
  try @json.parse(clean, reject_duplicate_keys=true) catch {
    e => Err(JsonParseError(e.to_string()))
  } noraise {
    j => Ok(j)
  }
}

///|
fn expect_object(j : Json, ctx : String) -> Result[Map[String, Json], HmmError] {
  match j {
    Object(m) => Ok(m)
    _ => Err(JsonSchemaError(ctx + " must be a JSON object"))
  }
}

///|
fn expect_string(j : Json, ctx : String) -> Result[String, HmmError] {
  match j {
    String(s) => Ok(s)
    _ => Err(JsonSchemaError(ctx + " must be a JSON string"))
  }
}

///|
fn expect_double(j : Json, ctx : String) -> Result[Double, HmmError] {
  match j {
    Number(v, ..) =>
      if is_finite(v) {
        Ok(v)
      } else {
        Err(JsonSchemaError(ctx + " must be a finite number"))
      }
    _ => Err(JsonSchemaError(ctx + " must be a JSON number"))
  }
}

///|
fn expect_int(j : Json, ctx : String) -> Result[Int32, HmmError] {
  match j {
    Number(v, ..) => {
      if !is_finite(v) {
        return Err(JsonSchemaError(ctx + " must be a finite integer"))
      }
      let rounded = @double.trunc(v)
      if (v - rounded).abs() > 1.0e-9 {
        return Err(
          JsonSchemaError(
            ctx + " must be an exact integer, got " + v.to_string(),
          ),
        )
      }
      if rounded < -2147483648.0 || rounded > 2147483647.0 {
        return Err(
          JsonSchemaError(
            ctx + " integer out of 32-bit signed range: " + v.to_string(),
          ),
        )
      }
      Ok(rounded.to_int())
    }
    _ => Err(JsonSchemaError(ctx + " must be a JSON integer"))
  }
}

///|
fn parse_u64_decimal_str(s : String, ctx : String) -> Result[UInt64, HmmError] {
  if s.is_empty() {
    return Err(JsonSchemaError(ctx + " must be a non-empty unsigned integer"))
  }
  let max_div10 = 1844674407370955161UL
  let max_mod10 = 5UL
  let mut acc = 0UL
  for ch in s {
    let code = ch.to_int()
    if code < 48 || code > 57 {
      return Err(
        JsonSchemaError(ctx + " must be an unsigned decimal integer string"),
      )
    }
    let digit = (code - 48).to_uint64()
    if acc > max_div10 || (acc == max_div10 && digit > max_mod10) {
      return Err(JsonSchemaError(ctx + " exceeds UInt64 range"))
    }
    acc = acc * 10UL + digit
  }
  Ok(acc)
}

///|
fn expect_u64(j : Json, ctx : String) -> Result[UInt64, HmmError] {
  match j {
    Number(v, ..) => {
      if !is_finite(v) || v < 0.0 {
        return Err(InvalidParameter(ctx + " must be a non-negative integer"))
      }
      let rounded = @double.trunc(v)
      if (v - rounded).abs() > 1.0e-9 {
        return Err(
          JsonSchemaError(
            ctx + " must be an exact integer, got " + v.to_string(),
          ),
        )
      }
      if rounded > 9007199254740991.0 {
        return Err(
          JsonSchemaError(
            ctx +
            " exceeds IEEE-754 exact integer range (use decimal string for > 2^53-1)",
          ),
        )
      }
      Ok(rounded.to_uint64())
    }
    String(s) => parse_u64_decimal_str(s, ctx)
    _ =>
      Err(
        JsonSchemaError(
          ctx + " must be a non-negative JSON integer or decimal string",
        ),
      )
  }
}

///|
fn reject_unknown_keys(
  obj : Map[String, Json],
  allowed : Array[String],
  ctx : String,
) -> Result[Unit, HmmError] {
  for k, _ in obj {
    if !allowed.contains(k) {
      return Err(JsonSchemaError(ctx + " contains unknown field '" + k + "'"))
    }
  }
  Ok(())
}

///|
fn check_optional_dim(
  obj : Map[String, Json],
  key : String,
  expected : Int32,
  ctx : String,
) -> Result[Unit, HmmError] {
  match obj.get(key) {
    None | Some(Null) => Ok(())
    Some(v) =>
      match expect_int(v, ctx + "." + key) {
        Err(e) => Err(e)
        Ok(actual) =>
          if actual != expected {
            Err(
              JsonSchemaError(
                ctx +
                "." +
                key +
                " (" +
                actual.to_string() +
                ") does not match inferred dimension (" +
                expected.to_string() +
                ")",
              ),
            )
          } else {
            Ok(())
          }
      }
  }
}

///|
fn expect_double_1d(j : Json, ctx : String) -> Result[Array[Double], HmmError] {
  match j {
    Array(arr) => {
      let out : Array[Double] = []
      for i in 0..<arr.length() {
        match expect_double(arr[i], ctx + "[" + i.to_string() + "]") {
          Ok(v) => out.push(v)
          Err(e) => return Err(e)
        }
      }
      Ok(out)
    }
    _ => Err(JsonSchemaError(ctx + " must be a JSON array of numbers"))
  }
}

///|
fn expect_double_2d(
  j : Json,
  ctx : String,
) -> Result[Array[Array[Double]], HmmError] {
  match j {
    Array(arr) => {
      let out : Array[Array[Double]] = []
      for i in 0..<arr.length() {
        match expect_double_1d(arr[i], ctx + "[" + i.to_string() + "]") {
          Ok(v) => out.push(v)
          Err(e) => return Err(e)
        }
      }
      Ok(out)
    }
    _ => Err(JsonSchemaError(ctx + " must be a 2D JSON array of numbers"))
  }
}

///|
fn expect_double_3d(
  j : Json,
  ctx : String,
) -> Result[Array[Array[Array[Double]]], HmmError] {
  match j {
    Array(arr) => {
      let out : Array[Array[Array[Double]]] = []
      for i in 0..<arr.length() {
        match expect_double_2d(arr[i], ctx + "[" + i.to_string() + "]") {
          Ok(v) => out.push(v)
          Err(e) => return Err(e)
        }
      }
      Ok(out)
    }
    _ => Err(JsonSchemaError(ctx + " must be a 3D JSON array of numbers"))
  }
}

///|
fn expect_double_4d(
  j : Json,
  ctx : String,
) -> Result[Array[Array[Array[Array[Double]]]], HmmError] {
  match j {
    Array(arr) => {
      let out : Array[Array[Array[Array[Double]]]] = []
      for i in 0..<arr.length() {
        match expect_double_3d(arr[i], ctx + "[" + i.to_string() + "]") {
          Ok(v) => out.push(v)
          Err(e) => return Err(e)
        }
      }
      Ok(out)
    }
    _ => Err(JsonSchemaError(ctx + " must be a 4D JSON array of numbers"))
  }
}

///|
fn expect_int_1d(j : Json, ctx : String) -> Result[Array[Int32], HmmError] {
  match j {
    Array(arr) => {
      let out : Array[Int32] = []
      for i in 0..<arr.length() {
        match expect_int(arr[i], ctx + "[" + i.to_string() + "]") {
          Ok(v) => out.push(v)
          Err(e) => return Err(e)
        }
      }
      Ok(out)
    }
    _ => Err(JsonSchemaError(ctx + " must be a JSON array of integers"))
  }
}

///|
fn expect_int_2d(
  j : Json,
  ctx : String,
) -> Result[Array[Array[Int32]], HmmError] {
  match j {
    Array(arr) => {
      let out : Array[Array[Int32]] = []
      for i in 0..<arr.length() {
        match expect_int_1d(arr[i], ctx + "[" + i.to_string() + "]") {
          Ok(v) => out.push(v)
          Err(e) => return Err(e)
        }
      }
      Ok(out)
    }
    _ => Err(JsonSchemaError(ctx + " must be a 2D JSON array of integers"))
  }
}

///|
fn get_required(
  obj : Map[String, Json],
  key : String,
  ctx : String,
) -> Result[Json, HmmError] {
  match obj.get(key) {
    Some(v) => Ok(v)
    None => Err(JsonSchemaError(ctx + " missing required field '" + key + "'"))
  }
}

///|
fn get_optional_double(
  obj : Map[String, Json],
  key : String,
  default_val : Double,
  ctx : String,
) -> Result[Double, HmmError] {
  match obj.get(key) {
    None | Some(Null) => Ok(default_val)
    Some(v) => expect_double(v, ctx + "." + key)
  }
}

///|
fn get_optional_int(
  obj : Map[String, Json],
  key : String,
  default_val : Int32,
  ctx : String,
) -> Result[Int32, HmmError] {
  match obj.get(key) {
    None | Some(Null) => Ok(default_val)
    Some(v) => expect_int(v, ctx + "." + key)
  }
}

///|
fn get_optional_string(
  obj : Map[String, Json],
  key : String,
  default_val : String,
  ctx : String,
) -> Result[String, HmmError] {
  match obj.get(key) {
    None | Some(Null) => Ok(default_val)
    Some(v) => expect_string(v, ctx + "." + key)
  }
}

///|
fn cov_type_to_str(ct : CovarianceType) -> String {
  match ct {
    Spherical => "spherical"
    Diag => "diag"
    Full => "full"
    Tied => "tied"
  }
}

///|
fn parse_cov_type(s : String) -> Result[CovarianceType, HmmError] {
  match s {
    "spherical" | "Spherical" => Ok(Spherical)
    "diag" | "Diag" => Ok(Diag)
    "full" | "Full" => Ok(Full)
    "tied" | "Tied" => Ok(Tied)
    _ =>
      Err(
        JsonSchemaError(
          "unknown covariance_type '" +
          s +
          "' (expected spherical|diag|full|tied)",
        ),
      )
  }
}

///|
fn parse_algorithm(s : String) -> Result[DecodeAlgorithm, HmmError] {
  match s {
    "viterbi" | "Viterbi" => Ok(Viterbi)
    "map" | "Map" | "MAP" => Ok(Map)
    _ =>
      Err(
        JsonSchemaError("unknown algorithm '" + s + "' (expected viterbi|map)"),
      )
  }
}

///|
/// Serialize a `CategoricalHMM` to a canonical JSON `Json` value.
pub fn CategoricalHMM::to_json_value(self : CategoricalHMM) -> Json {
  {
    "model_type": ToJson::to_json("categorical"),
    "n_components": ToJson::to_json(self.n_components),
    "n_features": ToJson::to_json(self.n_features),
    "startprob": ToJson::to_json(self.startprob),
    "transmat": ToJson::to_json(self.transmat),
    "emissionprob": ToJson::to_json(self.emissionprob),
    "emissionprob_prior": ToJson::to_json(self.emissionprob_prior),
    "min_prob": ToJson::to_json(self.min_prob),
  }
}

///|
/// Serialize a `CategoricalHMM` to a JSON string.
pub fn CategoricalHMM::to_json_string(self : CategoricalHMM) -> String {
  self.to_json_value().stringify()
}

///|
/// Deserialize and strictly validate a `CategoricalHMM` from a `Json` value.
pub fn CategoricalHMM::from_json_value(
  j : Json,
) -> Result[CategoricalHMM, HmmError] {
  let obj = match expect_object(j, "CategoricalHMM") {
    Ok(o) => o
    Err(e) => return Err(e)
  }
  match
    reject_unknown_keys(
      obj,
      [
        "model_type", "n_components", "n_features", "startprob", "transmat", "emissionprob",
        "emissionprob_prior", "min_prob",
      ],
      "CategoricalHMM",
    ) {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  match obj.get("model_type") {
    Some(String("categorical")) | None => ()
    Some(_) =>
      return Err(
        JsonSchemaError("expected model_type 'categorical' for CategoricalHMM"),
      )
  }
  let sp = match get_required(obj, "startprob", "CategoricalHMM") {
    Ok(v) =>
      match expect_double_1d(v, "startprob") {
        Ok(a) => a
        Err(e) => return Err(e)
      }
    Err(e) => return Err(e)
  }
  let tm = match get_required(obj, "transmat", "CategoricalHMM") {
    Ok(v) =>
      match expect_double_2d(v, "transmat") {
        Ok(a) => a
        Err(e) => return Err(e)
      }
    Err(e) => return Err(e)
  }
  let em = match get_required(obj, "emissionprob", "CategoricalHMM") {
    Ok(v) =>
      match expect_double_2d(v, "emissionprob") {
        Ok(a) => a
        Err(e) => return Err(e)
      }
    Err(e) => return Err(e)
  }
  let prior = match
    get_optional_double(obj, "emissionprob_prior", 1.0, "CategoricalHMM") {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let mp = match get_optional_double(obj, "min_prob", 0.0, "CategoricalHMM") {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let model = match
    CategoricalHMM::new(sp, tm, em, emissionprob_prior=prior, min_prob=mp) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  match
    check_optional_dim(
      obj,
      "n_components",
      model.n_components,
      "CategoricalHMM",
    ) {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  match
    check_optional_dim(obj, "n_features", model.n_features, "CategoricalHMM") {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  Ok(model)
}

///|
/// Deserialize and strictly validate a `CategoricalHMM` from a JSON string.
pub fn CategoricalHMM::from_json_string(
  text : String,
) -> Result[CategoricalHMM, HmmError] {
  match parse_json_strict(text) {
    Ok(j) => CategoricalHMM::from_json_value(j)
    Err(e) => Err(e)
  }
}

///|
/// Serialize a `GaussianHMM` to a canonical JSON `Json` value.
pub fn GaussianHMM::to_json_value(self : GaussianHMM) -> Json {
  let cov_json : Json = match self.covars {
    SphericalCov(v) => ToJson::to_json(v)
    DiagCov(m) => ToJson::to_json(m)
    FullCov(t) => ToJson::to_json(t)
    TiedCov(m) => ToJson::to_json(m)
  }
  {
    "model_type": ToJson::to_json("gaussian"),
    "covariance_type": ToJson::to_json(cov_type_to_str(self.covariance_type)),
    "n_components": ToJson::to_json(self.n_components),
    "n_features": ToJson::to_json(self.n_features),
    "startprob": ToJson::to_json(self.startprob),
    "transmat": ToJson::to_json(self.transmat),
    "means": ToJson::to_json(self.means),
    "covars": cov_json,
    "min_covar": ToJson::to_json(self.min_covar),
    "means_prior": ToJson::to_json(self.means_prior),
    "means_weight": ToJson::to_json(self.means_weight),
    "covars_prior": ToJson::to_json(self.covars_prior),
    "covars_weight": ToJson::to_json(self.covars_weight),
  }
}

///|
/// Serialize a `GaussianHMM` to a JSON string.
pub fn GaussianHMM::to_json_string(self : GaussianHMM) -> String {
  self.to_json_value().stringify()
}

///|
/// Deserialize and strictly validate a `GaussianHMM` from a `Json` value.
pub fn GaussianHMM::from_json_value(j : Json) -> Result[GaussianHMM, HmmError] {
  let obj = match expect_object(j, "GaussianHMM") {
    Ok(o) => o
    Err(e) => return Err(e)
  }
  match
    reject_unknown_keys(
      obj,
      [
        "model_type", "covariance_type", "n_components", "n_features", "startprob",
        "transmat", "means", "covars", "min_covar", "means_prior", "means_weight",
        "covars_prior", "covars_weight",
      ],
      "GaussianHMM",
    ) {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  match obj.get("model_type") {
    Some(String("gaussian")) | None => ()
    Some(_) =>
      return Err(
        JsonSchemaError("expected model_type 'gaussian' for GaussianHMM"),
      )
  }
  let ct_str = match
    get_optional_string(obj, "covariance_type", "diag", "GaussianHMM") {
    Ok(s) => s
    Err(e) => return Err(e)
  }
  let ct = match parse_cov_type(ct_str) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let sp = match get_required(obj, "startprob", "GaussianHMM") {
    Ok(v) =>
      match expect_double_1d(v, "startprob") {
        Ok(a) => a
        Err(e) => return Err(e)
      }
    Err(e) => return Err(e)
  }
  let tm = match get_required(obj, "transmat", "GaussianHMM") {
    Ok(v) =>
      match expect_double_2d(v, "transmat") {
        Ok(a) => a
        Err(e) => return Err(e)
      }
    Err(e) => return Err(e)
  }
  let means = match get_required(obj, "means", "GaussianHMM") {
    Ok(v) =>
      match expect_double_2d(v, "means") {
        Ok(a) => a
        Err(e) => return Err(e)
      }
    Err(e) => return Err(e)
  }
  let cov_raw = match get_required(obj, "covars", "GaussianHMM") {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let covars : GaussianCovars = match ct {
    Spherical =>
      match expect_double_1d(cov_raw, "covars") {
        Ok(v) => SphericalCov(v)
        Err(e) => return Err(e)
      }
    Diag =>
      match expect_double_2d(cov_raw, "covars") {
        Ok(m) => DiagCov(m)
        Err(e) => return Err(e)
      }
    Full =>
      match expect_double_3d(cov_raw, "covars") {
        Ok(t) => FullCov(t)
        Err(e) => return Err(e)
      }
    Tied =>
      match expect_double_2d(cov_raw, "covars") {
        Ok(m) => TiedCov(m)
        Err(e) => return Err(e)
      }
  }
  let min_covar = match
    get_optional_double(obj, "min_covar", 1.0e-3, "GaussianHMM") {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let means_prior = match
    get_optional_double(obj, "means_prior", 0.0, "GaussianHMM") {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let means_weight = match
    get_optional_double(obj, "means_weight", 0.0, "GaussianHMM") {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let covars_prior = match
    get_optional_double(obj, "covars_prior", 0.0, "GaussianHMM") {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let covars_weight = match
    get_optional_double(obj, "covars_weight", 0.0, "GaussianHMM") {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let model = match
    GaussianHMM::new(
      sp,
      tm,
      means,
      covars,
      min_covar~,
      means_prior~,
      means_weight~,
      covars_prior~,
      covars_weight~,
    ) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  match
    check_optional_dim(obj, "n_components", model.n_components, "GaussianHMM") {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  match check_optional_dim(obj, "n_features", model.n_features, "GaussianHMM") {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  Ok(model)
}

///|
/// Deserialize and strictly validate a `GaussianHMM` from a JSON string.
pub fn GaussianHMM::from_json_string(
  text : String,
) -> Result[GaussianHMM, HmmError] {
  match parse_json_strict(text) {
    Ok(j) => GaussianHMM::from_json_value(j)
    Err(e) => Err(e)
  }
}

///|
/// Serialize a `PoissonHMM` to a canonical JSON `Json` value.
pub fn PoissonHMM::to_json_value(self : PoissonHMM) -> Json {
  {
    "model_type": ToJson::to_json("poisson"),
    "n_components": ToJson::to_json(self.n_components),
    "n_features": ToJson::to_json(self.n_features),
    "startprob": ToJson::to_json(self.startprob),
    "transmat": ToJson::to_json(self.transmat),
    "lambdas": ToJson::to_json(self.lambdas),
    "lambdas_prior": ToJson::to_json(self.lambdas_prior),
    "lambdas_weight": ToJson::to_json(self.lambdas_weight),
    "min_lambda": ToJson::to_json(self.min_lambda),
  }
}

///|
/// Serialize a `PoissonHMM` to a JSON string.
pub fn PoissonHMM::to_json_string(self : PoissonHMM) -> String {
  self.to_json_value().stringify()
}

///|
/// Deserialize and strictly validate a `PoissonHMM` from a `Json` value.
pub fn PoissonHMM::from_json_value(j : Json) -> Result[PoissonHMM, HmmError] {
  let obj = match expect_object(j, "PoissonHMM") {
    Ok(o) => o
    Err(e) => return Err(e)
  }
  match
    reject_unknown_keys(
      obj,
      [
        "model_type", "n_components", "n_features", "startprob", "transmat", "lambdas",
        "lambdas_prior", "lambdas_weight", "min_lambda",
      ],
      "PoissonHMM",
    ) {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  match obj.get("model_type") {
    Some(String("poisson")) | None => ()
    Some(_) =>
      return Err(
        JsonSchemaError("expected model_type 'poisson' for PoissonHMM"),
      )
  }
  let sp = match get_required(obj, "startprob", "PoissonHMM") {
    Ok(v) =>
      match expect_double_1d(v, "startprob") {
        Ok(a) => a
        Err(e) => return Err(e)
      }
    Err(e) => return Err(e)
  }
  let tm = match get_required(obj, "transmat", "PoissonHMM") {
    Ok(v) =>
      match expect_double_2d(v, "transmat") {
        Ok(a) => a
        Err(e) => return Err(e)
      }
    Err(e) => return Err(e)
  }
  let lam = match get_required(obj, "lambdas", "PoissonHMM") {
    Ok(v) =>
      match expect_double_2d(v, "lambdas") {
        Ok(a) => a
        Err(e) => return Err(e)
      }
    Err(e) => return Err(e)
  }
  let lp = match get_optional_double(obj, "lambdas_prior", 0.0, "PoissonHMM") {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let lw = match get_optional_double(obj, "lambdas_weight", 0.0, "PoissonHMM") {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let ml = match get_optional_double(obj, "min_lambda", 1.0e-6, "PoissonHMM") {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let model = match
    PoissonHMM::new(
      sp,
      tm,
      lam,
      lambdas_prior=lp,
      lambdas_weight=lw,
      min_lambda=ml,
    ) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  match
    check_optional_dim(obj, "n_components", model.n_components, "PoissonHMM") {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  match check_optional_dim(obj, "n_features", model.n_features, "PoissonHMM") {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  Ok(model)
}

///|
/// Deserialize and strictly validate a `PoissonHMM` from a JSON string.
pub fn PoissonHMM::from_json_string(
  text : String,
) -> Result[PoissonHMM, HmmError] {
  match parse_json_strict(text) {
    Ok(j) => PoissonHMM::from_json_value(j)
    Err(e) => Err(e)
  }
}

///|
/// Serialize a `GMMHMM` to a canonical JSON `Json` value.
pub fn GMMHMM::to_json_value(self : GMMHMM) -> Json {
  let cov_json : Json = match self.covars {
    GmmSphericalCov(m) => ToJson::to_json(m)
    GmmDiagCov(t) => ToJson::to_json(t)
    GmmFullCov(q) => ToJson::to_json(q)
    GmmTiedCov(t) => ToJson::to_json(t)
  }
  {
    "model_type": ToJson::to_json("gmm"),
    "covariance_type": ToJson::to_json(cov_type_to_str(self.covariance_type)),
    "n_components": ToJson::to_json(self.n_components),
    "n_mix": ToJson::to_json(self.n_mix),
    "n_features": ToJson::to_json(self.n_features),
    "startprob": ToJson::to_json(self.startprob),
    "transmat": ToJson::to_json(self.transmat),
    "weights": ToJson::to_json(self.weights),
    "means": ToJson::to_json(self.means),
    "covars": cov_json,
    "min_covar": ToJson::to_json(self.min_covar),
    "weights_prior": ToJson::to_json(self.weights_prior),
  }
}

///|
/// Serialize a `GMMHMM` to a JSON string.
pub fn GMMHMM::to_json_string(self : GMMHMM) -> String {
  self.to_json_value().stringify()
}

///|
/// Deserialize and strictly validate a `GMMHMM` from a `Json` value.
pub fn GMMHMM::from_json_value(j : Json) -> Result[GMMHMM, HmmError] {
  let obj = match expect_object(j, "GMMHMM") {
    Ok(o) => o
    Err(e) => return Err(e)
  }
  match
    reject_unknown_keys(
      obj,
      [
        "model_type", "covariance_type", "n_components", "n_mix", "n_features", "startprob",
        "transmat", "weights", "means", "covars", "min_covar", "weights_prior",
      ],
      "GMMHMM",
    ) {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  match obj.get("model_type") {
    Some(String("gmm")) | None => ()
    Some(_) =>
      return Err(JsonSchemaError("expected model_type 'gmm' for GMMHMM"))
  }
  let ct_str = match
    get_optional_string(obj, "covariance_type", "diag", "GMMHMM") {
    Ok(s) => s
    Err(e) => return Err(e)
  }
  let ct = match parse_cov_type(ct_str) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let sp = match get_required(obj, "startprob", "GMMHMM") {
    Ok(v) =>
      match expect_double_1d(v, "startprob") {
        Ok(a) => a
        Err(e) => return Err(e)
      }
    Err(e) => return Err(e)
  }
  let tm = match get_required(obj, "transmat", "GMMHMM") {
    Ok(v) =>
      match expect_double_2d(v, "transmat") {
        Ok(a) => a
        Err(e) => return Err(e)
      }
    Err(e) => return Err(e)
  }
  let weights = match get_required(obj, "weights", "GMMHMM") {
    Ok(v) =>
      match expect_double_2d(v, "weights") {
        Ok(a) => a
        Err(e) => return Err(e)
      }
    Err(e) => return Err(e)
  }
  let means = match get_required(obj, "means", "GMMHMM") {
    Ok(v) =>
      match expect_double_3d(v, "means") {
        Ok(a) => a
        Err(e) => return Err(e)
      }
    Err(e) => return Err(e)
  }
  let cov_raw = match get_required(obj, "covars", "GMMHMM") {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let covars : GmmCovars = match ct {
    Spherical =>
      match expect_double_2d(cov_raw, "covars") {
        Ok(m) => GmmSphericalCov(m)
        Err(e) => return Err(e)
      }
    Diag =>
      match expect_double_3d(cov_raw, "covars") {
        Ok(t) => GmmDiagCov(t)
        Err(e) => return Err(e)
      }
    Full =>
      match expect_double_4d(cov_raw, "covars") {
        Ok(q) => GmmFullCov(q)
        Err(e) => return Err(e)
      }
    Tied =>
      match expect_double_3d(cov_raw, "covars") {
        Ok(t) => GmmTiedCov(t)
        Err(e) => return Err(e)
      }
  }
  let min_covar = match
    get_optional_double(obj, "min_covar", 1.0e-3, "GMMHMM") {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let weights_prior = match
    get_optional_double(obj, "weights_prior", 1.0, "GMMHMM") {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let model = match
    GMMHMM::new(sp, tm, weights, means, covars, min_covar~, weights_prior~) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  match check_optional_dim(obj, "n_components", model.n_components, "GMMHMM") {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  match check_optional_dim(obj, "n_mix", model.n_mix, "GMMHMM") {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  match check_optional_dim(obj, "n_features", model.n_features, "GMMHMM") {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  Ok(model)
}

///|
/// Deserialize and strictly validate a `GMMHMM` from a JSON string.
pub fn GMMHMM::from_json_string(text : String) -> Result[GMMHMM, HmmError] {
  match parse_json_strict(text) {
    Ok(j) => GMMHMM::from_json_value(j)
    Err(e) => Err(e)
  }
}

///|
/// Serialize any `HmmModel` to its canonical `Json` representation.
pub fn HmmModel::to_json_value(self : HmmModel) -> Json {
  match self {
    Categorical(m) => m.to_json_value()
    Gaussian(m) => m.to_json_value()
    Poisson(m) => m.to_json_value()
    Gmm(m) => m.to_json_value()
  }
}

///|
/// Deserialize any `HmmModel` discriminated by `"model_type"`.
pub fn HmmModel::from_json_value(j : Json) -> Result[HmmModel, HmmError] {
  let obj = match expect_object(j, "model") {
    Ok(o) => o
    Err(e) => return Err(e)
  }
  let kind_j = match get_required(obj, "model_type", "model") {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let kind = match expect_string(kind_j, "model.model_type") {
    Ok(s) => s
    Err(e) => return Err(e)
  }
  match kind {
    "categorical" =>
      match CategoricalHMM::from_json_value(j) {
        Ok(m) => Ok(Categorical(m))
        Err(e) => Err(e)
      }
    "gaussian" =>
      match GaussianHMM::from_json_value(j) {
        Ok(m) => Ok(Gaussian(m))
        Err(e) => Err(e)
      }
    "poisson" =>
      match PoissonHMM::from_json_value(j) {
        Ok(m) => Ok(Poisson(m))
        Err(e) => Err(e)
      }
    "gmm" =>
      match GMMHMM::from_json_value(j) {
        Ok(m) => Ok(Gmm(m))
        Err(e) => Err(e)
      }
    _ =>
      Err(
        JsonSchemaError(
          "unknown model_type '" +
          kind +
          "' (expected categorical|gaussian|poisson|gmm)",
        ),
      )
  }
}

///|
/// Deserialize a `FitOptions` JSON object (or use defaults when absent).
fn parse_fit_options_json(
  j : Json?,
  default_params : String,
) -> Result[FitOptions, HmmError] {
  match j {
    None | Some(Null) => Ok(FitOptions::default(params=default_params))
    Some(v) => {
      let obj = match expect_object(v, "fit_options") {
        Ok(o) => o
        Err(e) => return Err(e)
      }
      match
        reject_unknown_keys(
          obj,
          [
            "n_iter", "tol", "params", "init_params", "startprob_prior", "transmat_prior",
            "seed",
          ],
          "fit_options",
        ) {
        Err(e) => return Err(e)
        Ok(_) => ()
      }
      let n_iter = match get_optional_int(obj, "n_iter", 100, "fit_options") {
        Ok(x) => x
        Err(e) => return Err(e)
      }
      let tol = match get_optional_double(obj, "tol", 1.0e-4, "fit_options") {
        Ok(x) => x
        Err(e) => return Err(e)
      }
      let params = match
        get_optional_string(obj, "params", default_params, "fit_options") {
        Ok(x) => x
        Err(e) => return Err(e)
      }
      let init_params = match
        get_optional_string(obj, "init_params", "", "fit_options") {
        Ok(x) => x
        Err(e) => return Err(e)
      }
      let sp_prior = match
        get_optional_double(obj, "startprob_prior", 1.0, "fit_options") {
        Ok(x) => x
        Err(e) => return Err(e)
      }
      let tm_prior = match
        get_optional_double(obj, "transmat_prior", 1.0, "fit_options") {
        Ok(x) => x
        Err(e) => return Err(e)
      }
      let seed_u64 : UInt64 = match obj.get("seed") {
        None | Some(Null) => 42UL
        Some(sv) =>
          match expect_u64(sv, "fit_options.seed") {
            Ok(x) => x
            Err(e) => return Err(e)
          }
      }
      let opts : FitOptions = {
        n_iter,
        tol,
        params,
        init_params,
        startprob_prior: sp_prior,
        transmat_prior: tm_prior,
        seed: seed_u64,
      }
      match validate_fit_options(opts) {
        Ok(_) => Ok(opts)
        Err(e) => Err(e)
      }
    }
  }
}

///|
/// Parse a complete JSON `HmmWorkload` document (`model` + `observations` + optional fields).
pub fn HmmWorkload::from_json_string(
  text : String,
) -> Result[HmmWorkload, HmmError] {
  let root = match parse_json_strict(text) {
    Ok(j) => j
    Err(e) => return Err(e)
  }
  let obj = match expect_object(root, "workload") {
    Ok(o) => o
    Err(e) => return Err(e)
  }
  match
    reject_unknown_keys(
      obj,
      [
        "title", "model", "observations", "lengths", "algorithm", "state_labels",
        "fit_options",
      ],
      "workload",
    ) {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  let title = match
    get_optional_string(obj, "title", "HMM Workload", "workload") {
    Ok(s) => s
    Err(e) => return Err(e)
  }
  let model_j = match get_required(obj, "model", "workload") {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let model = match HmmModel::from_json_value(model_j) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  let obs_j = match get_required(obj, "observations", "workload") {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let (observations, default_params) : (HmmObservations, String) = match model {
    Categorical(_) =>
      match expect_int_1d(obs_j, "observations") {
        Ok(a) => (CategoricalObs(a), "ste")
        Err(e) => return Err(e)
      }
    Gaussian(_) =>
      match expect_double_2d(obs_j, "observations") {
        Ok(a) => (ContinuousObs(a), "stmc")
        Err(e) => return Err(e)
      }
    Poisson(_) =>
      match expect_int_2d(obs_j, "observations") {
        Ok(a) => (CountObs(a), "stl")
        Err(e) => return Err(e)
      }
    Gmm(_) =>
      match expect_double_2d(obs_j, "observations") {
        Ok(a) => (ContinuousObs(a), "stmcw")
        Err(e) => return Err(e)
      }
  }
  let lengths : Array[Int32]? = match obj.get("lengths") {
    None | Some(Null) => None
    Some(v) =>
      match expect_int_1d(v, "lengths") {
        Ok(a) => Some(a)
        Err(e) => return Err(e)
      }
  }
  let alg_str = match
    get_optional_string(obj, "algorithm", "viterbi", "workload") {
    Ok(s) => s
    Err(e) => return Err(e)
  }
  let algorithm = match parse_algorithm(alg_str) {
    Ok(a) => a
    Err(e) => return Err(e)
  }
  let state_labels : Array[String] = match obj.get("state_labels") {
    None | Some(Null) => []
    Some(Array(arr)) => {
      let labels : Array[String] = []
      for i in 0..<arr.length() {
        match expect_string(arr[i], "state_labels[" + i.to_string() + "]") {
          Ok(s) => labels.push(s)
          Err(e) => return Err(e)
        }
      }
      labels
    }
    Some(_) =>
      return Err(JsonSchemaError("state_labels must be an array of strings"))
  }
  let fit_options = match
    parse_fit_options_json(obj.get("fit_options"), default_params) {
    Ok(fo) => fo
    Err(e) => return Err(e)
  }
  Ok({
    title,
    model,
    observations,
    lengths,
    algorithm,
    state_labels,
    fit_options,
  })
}

///|
/// Serialize a `HmmWorkload` back to canonical JSON.
pub fn HmmWorkload::to_json_value(self : HmmWorkload) -> Json {
  let obs_j : Json = match self.observations {
    CategoricalObs(a) => ToJson::to_json(a)
    ContinuousObs(a) => ToJson::to_json(a)
    CountObs(a) => ToJson::to_json(a)
  }
  let alg_str = match self.algorithm {
    Viterbi => "viterbi"
    Map => "map"
  }
  let seed_json : Json = if self.fit_options.seed <= 9007199254740991UL {
    Json::number(self.fit_options.seed.to_double())
  } else {
    ToJson::to_json(self.fit_options.seed.to_string())
  }
  let base : Map[String, Json] = Map([
    ("title", ToJson::to_json(self.title)),
    ("model", self.model.to_json_value()),
    ("observations", obs_j),
    ("algorithm", ToJson::to_json(alg_str)),
    ("state_labels", ToJson::to_json(self.state_labels)),
    (
      "fit_options",
      {
        "n_iter": ToJson::to_json(self.fit_options.n_iter),
        "tol": ToJson::to_json(self.fit_options.tol),
        "params": ToJson::to_json(self.fit_options.params),
        "init_params": ToJson::to_json(self.fit_options.init_params),
        "startprob_prior": ToJson::to_json(self.fit_options.startprob_prior),
        "transmat_prior": ToJson::to_json(self.fit_options.transmat_prior),
        "seed": seed_json,
      },
    ),
  ])
  match self.lengths {
    Some(ls) => base["lengths"] = ToJson::to_json(ls)
    None => ()
  }
  Json::object(base)
}

///|
/// Serialize a `HmmWorkload` to a JSON string.
pub fn HmmWorkload::to_json_string(self : HmmWorkload) -> String {
  self.to_json_value().stringify()
}

///|
/// Strictly validate that a `HmmWorkload`'s model, observations, lengths, and fit options
/// are mutually consistent and pass fail-closed domain checks.
pub fn HmmWorkload::validate(self : HmmWorkload) -> Result[Unit, HmmError] {
  match validate_fit_options(self.fit_options) {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  match (self.model, self.observations) {
    (Categorical(m), CategoricalObs(obs)) =>
      match m.score(obs, lengths?=self.lengths) {
        Ok(_) => Ok(())
        Err(e) => Err(e)
      }
    (Gaussian(m), ContinuousObs(obs)) =>
      match m.score(obs, lengths?=self.lengths) {
        Ok(_) => Ok(())
        Err(e) => Err(e)
      }
    (Poisson(m), CountObs(obs)) =>
      match m.score(obs, lengths?=self.lengths) {
        Ok(_) => Ok(())
        Err(e) => Err(e)
      }
    (Gmm(m), ContinuousObs(obs)) =>
      match m.score(obs, lengths?=self.lengths) {
        Ok(_) => Ok(())
        Err(e) => Err(e)
      }
    _ =>
      Err(JsonSchemaError("observations variant does not match model variant"))
  }
}

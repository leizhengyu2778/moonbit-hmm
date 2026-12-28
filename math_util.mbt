///|
/// Check whether a floating-point number is finite (neither NaN nor +/-infinity).
pub fn is_finite(x : Double) -> Bool {
  !x.is_nan() && !x.is_inf()
}

///|
/// Safe natural logarithm returning `-infinity` for non-positive inputs (`x <= 0.0`).
pub fn safe_log(x : Double) -> Double {
  if x <= 0.0 {
    @double.neg_infinity
  } else {
    @math.ln(x)
  }
}

///|
/// Numerically stable two-term log-sum-exp: `ln(exp(a) + exp(b))`.
pub fn logaddexp(a : Double, b : Double) -> Double {
  if a == @double.neg_infinity {
    b
  } else if b == @double.neg_infinity {
    a
  } else if a >= b {
    a + @math.ln_1p(@math.exp(b - a))
  } else {
    b + @math.ln_1p(@math.exp(a - b))
  }
}

///|
/// Numerically stable log-sum-exp over an array: `ln(sum_i exp(xs[i]))`.
/// Returns `-infinity` for an empty array or when all entries are `-infinity`.
pub fn logsumexp(xs : Array[Double]) -> Double {
  if xs.is_empty() {
    return @double.neg_infinity
  }
  let mut max_v = @double.neg_infinity
  for x in xs {
    if x.is_nan() {
      return @double.not_a_number
    }
    if x > max_v {
      max_v = x
    }
  }
  if max_v == @double.neg_infinity {
    return @double.neg_infinity
  }
  if max_v == @double.infinity {
    return @double.infinity
  }
  let mut acc = 0.0
  for x in xs {
    if x != @double.neg_infinity {
      acc += @math.exp(x - max_v)
    }
  }
  max_v + @math.ln(acc)
}

///|
/// Normalize a log-probability vector in place so that `sum_i exp(xs[i]) = 1`.
/// Returns the log normalizer `logsumexp(xs)`.
pub fn log_normalize_inplace(xs : Array[Double]) -> Double {
  let lse = logsumexp(xs)
  if is_finite(lse) {
    for i in 0..<xs.length() {
      if xs[i] != @double.neg_infinity {
        xs[i] = xs[i] - lse
      }
    }
  }
  lse
}

///|
/// Return a normalized copy of a log-probability vector.
pub fn log_normalize(xs : Array[Double]) -> Array[Double] {
  let out = xs.copy()
  ignore(log_normalize_inplace(out))
  out
}

///|
/// Normalize a non-negative vector in place so its entries sum to `1.0`.
/// Returns `true` if normalization succeeded (sum > 0), `false` if sum == 0.
pub fn normalize_inplace(xs : Array[Double]) -> Bool {
  let mut s = 0.0
  for x in xs {
    s += x
  }
  if s <= 0.0 || !is_finite(s) {
    return false
  }
  for i in 0..<xs.length() {
    xs[i] = xs[i] / s
  }
  true
}

///|
/// Natural logarithm of the Gamma function `ln(Gamma(z))` for `z > 0`,
/// using Lanczos approximation (g = 7, 9-term Godfrey coefficients, ~15-digit accuracy).
pub fn lgamma(z : Double) -> Double {
  if z <= 0.0 || !is_finite(z) {
    return @double.not_a_number
  }
  let coeffs : Array[Double] = [
    0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313,
    -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6,
    1.5056327351493116e-7,
  ]
  if z < 0.5 {
    // Reflection formula: Gamma(z) * Gamma(1 - z) = pi / sin(pi * z)
    let sin_pz = @math.sin(@math.PI * z).abs()
    @math.ln(@math.PI / sin_pz) - lgamma(1.0 - z)
  } else {
    let zm1 = z - 1.0
    let mut x = coeffs[0]
    for i in 1..<coeffs.length() {
      x += coeffs[i] / (zm1 + i.to_double())
    }
    let t = zm1 + 7.5
    0.5 * @math.ln(2.0 * @math.PI) + (zm1 + 0.5) * @math.ln(t) - t + @math.ln(x)
  }
}

///|
/// Exact natural logarithm of `k!` for non-negative integer `k`.
/// Uses exact precomputed table for `k <= 20` and Lanczos `lgamma(k + 1)` for `k > 20`.
pub fn log_factorial(k : Int32) -> Double {
  if k < 0 {
    return @double.not_a_number
  }
  if k <= 1 {
    return 0.0
  }
  if k <= 20 {
    let mut fact = 1.0
    for i in 2..<=k {
      fact *= i.to_double()
    }
    return @math.ln(fact)
  }
  lgamma((k + 1).to_double())
}

///|
/// Compute the lower-triangular Cholesky factor `L` of a symmetric positive-definite
/// matrix `A` such that `A = L * L^T`.
/// Rejects non-square, non-finite, asymmetric, or non-positive-definite matrices.
pub fn cholesky_lower(
  mat : Array[Array[Double]],
) -> Result[Array[Array[Double]], HmmError] {
  let n = mat.length()
  if n == 0 {
    return Err(InvalidCovariance("covariance matrix must be non-empty"))
  }
  for i in 0..<n {
    if mat[i].length() != n {
      return Err(InvalidCovariance("covariance matrix must be square"))
    }
    for j in 0..<n {
      let v = mat[i][j]
      if !is_finite(v) {
        return Err(
          InvalidCovariance("covariance matrix contains NaN or infinity"),
        )
      }
    }
  }
  for i in 0..<n {
    for j in (i + 1)..<n {
      let a = mat[i][j]
      let b = mat[j][i]
      let scale = a.abs().max(b.abs()).max(1.0)
      if (a - b).abs() > 1.0e-7 * scale {
        return Err(InvalidCovariance("covariance matrix is not symmetric"))
      }
    }
  }
  let l : Array[Array[Double]] = Array::makei(n, fn(_) { Array::make(n, 0.0) })
  for i in 0..<n {
    for j in 0..<=i {
      let mut sum = 0.0
      for k in 0..<j {
        sum += l[i][k] * l[j][k]
      }
      if i == j {
        let diag = mat[i][i] - sum
        if diag <= 0.0 || !is_finite(diag) {
          return Err(
            InvalidCovariance("covariance matrix is not positive definite"),
          )
        }
        l[i][j] = diag.sqrt()
      } else {
        let a_sym = 0.5 * (mat[i][j] + mat[j][i])
        l[i][j] = (a_sym - sum) / l[j][j]
      }
    }
  }
  Ok(l)
}

///|
/// Solve `L * y = b` for lower-triangular `L` via forward substitution.
pub fn solve_lower_triangular(
  l : Array[Array[Double]],
  b : Array[Double],
) -> Array[Double] {
  let n = l.length()
  let y = Array::make(n, 0.0)
  for i in 0..<n {
    let mut sum = b[i]
    for k in 0..<i {
      sum -= l[i][k] * y[k]
    }
    y[i] = sum / l[i][i]
  }
  y
}

///|
/// Solve `L^T * x = y` for lower-triangular `L` via backward substitution.
pub fn solve_upper_triangular_transpose(
  l : Array[Array[Double]],
  y : Array[Double],
) -> Array[Double] {
  let n = l.length()
  let x = Array::make(n, 0.0)
  for rev in 0..<n {
    let i = n - 1 - rev
    let mut sum = y[i]
    for k in (i + 1)..<n {
      sum -= l[k][i] * x[k]
    }
    x[i] = sum / l[i][i]
  }
  x
}

///|
/// Compute `(log_det(A), A^-1)` for a symmetric positive-definite matrix `A`
/// via Cholesky factorization.
pub fn spd_logdet_and_inv(
  mat : Array[Array[Double]],
) -> Result[(Double, Array[Array[Double]]), HmmError] {
  let l = match cholesky_lower(mat) {
    Ok(v) => v
    Err(e) => return Err(e)
  }
  let n = l.length()
  let mut log_det = 0.0
  for i in 0..<n {
    log_det += 2.0 * @math.ln(l[i][i])
  }
  let inv : Array[Array[Double]] = Array::makei(n, fn(_) { Array::make(n, 0.0) })
  for col in 0..<n {
    let e = Array::make(n, 0.0)
    e[col] = 1.0
    let y = solve_lower_triangular(l, e)
    let x = solve_upper_triangular_transpose(l, y)
    for row in 0..<n {
      inv[row][col] = x[row]
    }
  }
  // Enforce exact symmetry on floating-point inverse
  for i in 0..<n {
    for j in (i + 1)..<n {
      let avg = 0.5 * (inv[i][j] + inv[j][i])
      inv[i][j] = avg
      inv[j][i] = avg
    }
  }
  Ok((log_det, inv))
}

///|
/// Compute multivariate Gaussian log-density for a single sample vector `x`
/// given mean `mu` and lower-triangular Cholesky factor `chol_l` (`cov = L L^T`)
/// with precomputed `log_det = 2 * sum_i ln(L[i][i])`.
pub fn log_mvn_single_from_chol(
  x : Array[Double],
  mu : Array[Double],
  chol_l : Array[Array[Double]],
  log_det : Double,
) -> Double {
  let d = mu.length()
  let diff = Array::makei(d, fn(j) { x[j] - mu[j] })
  let sol = solve_lower_triangular(chol_l, diff)
  let mut quad = 0.0
  for v in sol {
    quad += v * v
  }
  -0.5 * (d.to_double() * @math.ln(2.0 * @math.PI) + log_det + quad)
}

///|
/// Compute `(T x N)` log-density matrix for diagonal Gaussians.
pub fn log_mvn_density_diag(
  obs : Array[Array[Double]],
  means : Array[Array[Double]],
  covars : Array[Array[Double]],
) -> Result[Array[Array[Double]], HmmError] {
  let n_samples = obs.length()
  let n_comp = means.length()
  if n_comp == 0 {
    return Err(InvalidDimension("means must be non-empty"))
  }
  let n_feat = means[0].length()
  if n_feat == 0 {
    return Err(InvalidDimension("means feature dimension must be positive"))
  }
  if covars.length() != n_comp {
    return Err(
      InvalidDimension("diag covars row count must equal means row count"),
    )
  }
  let log_2pi = @math.ln(2.0 * @math.PI)
  let tiny = 1.0e-300
  let log_det_c = Array::make(n_comp, 0.0)
  for c in 0..<n_comp {
    if means[c].length() != n_feat {
      return Err(
        InvalidDimension("means row length must equal feature dimension"),
      )
    }
    if covars[c].length() != n_feat {
      return Err(
        InvalidDimension("diag covars row length must equal feature dimension"),
      )
    }
    let mut ld = 0.0
    for f in 0..<n_feat {
      let cv = covars[c][f]
      if !is_finite(cv) || cv <= 0.0 {
        return Err(
          InvalidCovariance(
            "diagonal covariance entries must be strictly positive",
          ),
        )
      }
      ld += @math.ln(cv.max(tiny))
    }
    log_det_c[c] = ld
  }
  let out : Array[Array[Double]] = Array::makei(n_samples, fn(_) {
    Array::make(n_comp, 0.0)
  })
  for t in 0..<n_samples {
    let xt = obs[t]
    if xt.length() != n_feat {
      return Err(
        InvalidDimension("observation row length must equal feature dimension"),
      )
    }
    for c in 0..<n_comp {
      let mut quad = 0.0
      for f in 0..<n_feat {
        let diff = xt[f] - means[c][f]
        quad += diff * diff / covars[c][f].max(tiny)
      }
      out[t][c] = -0.5 * (n_feat.to_double() * log_2pi + log_det_c[c] + quad)
    }
  }
  Ok(out)
}

///|
/// Compute `(T x N)` log-density matrix for spherical Gaussians.
pub fn log_mvn_density_spherical(
  obs : Array[Array[Double]],
  means : Array[Array[Double]],
  covars : Array[Double],
) -> Result[Array[Array[Double]], HmmError] {
  let n_comp = means.length()
  if n_comp == 0 {
    return Err(InvalidDimension("means must be non-empty"))
  }
  if covars.length() != n_comp {
    return Err(
      InvalidDimension("spherical covars length must equal means row count"),
    )
  }
  let n_feat = means[0].length()
  let diag_cov : Array[Array[Double]] = Array::makei(n_comp, fn(c) {
    Array::make(n_feat, covars[c])
  })
  log_mvn_density_diag(obs, means, diag_cov)
}

///|
/// Compute `(T x N)` log-density matrix for full-covariance Gaussians using Cholesky.
pub fn log_mvn_density_full(
  obs : Array[Array[Double]],
  means : Array[Array[Double]],
  covars : Array[Array[Array[Double]]],
  min_covar~ : Double = 1.0e-7,
) -> Result[Array[Array[Double]], HmmError] {
  let n_samples = obs.length()
  let n_comp = means.length()
  if n_comp == 0 {
    return Err(InvalidDimension("means must be non-empty"))
  }
  let n_feat = means[0].length()
  if n_feat == 0 {
    return Err(InvalidDimension("means feature dimension must be positive"))
  }
  if covars.length() != n_comp {
    return Err(InvalidDimension("full covars count must equal means row count"))
  }
  let chols : Array[Array[Array[Double]]] = []
  let log_dets : Array[Double] = []
  for c in 0..<n_comp {
    if means[c].length() != n_feat {
      return Err(
        InvalidDimension("means row length must equal feature dimension"),
      )
    }
    if covars[c].length() != n_feat {
      return Err(
        InvalidDimension(
          "full covariance matrix dimension must equal feature dimension",
        ),
      )
    }
    let l = match cholesky_lower(covars[c]) {
      Ok(v) => v
      Err(_) => {
        if covars[c].length() != n_feat {
          return Err(
            InvalidDimension(
              "full covariance matrix dimension must equal feature dimension",
            ),
          )
        }
        for r in 0..<n_feat {
          if covars[c][r].length() != n_feat {
            return Err(InvalidCovariance("covariance matrix must be square"))
          }
        }
        // Fallback jitter matching hmmlearn._log_multivariate_normal_density_full
        let reg : Array[Array[Double]] = Array::makei(n_feat, fn(i) {
          Array::makei(n_feat, fn(j) {
            covars[c][i][j] + (if i == j { min_covar } else { 0.0 })
          })
        })
        match cholesky_lower(reg) {
          Ok(v) => v
          Err(e) => return Err(e)
        }
      }
    }
    let mut ld = 0.0
    for i in 0..<n_feat {
      ld += 2.0 * @math.ln(l[i][i])
    }
    chols.push(l)
    log_dets.push(ld)
  }
  let out : Array[Array[Double]] = Array::makei(n_samples, fn(_) {
    Array::make(n_comp, 0.0)
  })
  for t in 0..<n_samples {
    let xt = obs[t]
    if xt.length() != n_feat {
      return Err(
        InvalidDimension("observation row length must equal feature dimension"),
      )
    }
    for c in 0..<n_comp {
      out[t][c] = log_mvn_single_from_chol(xt, means[c], chols[c], log_dets[c])
    }
  }
  Ok(out)
}

///|
/// Compute `(T x N)` log-density matrix for tied-covariance Gaussians.
pub fn log_mvn_density_tied(
  obs : Array[Array[Double]],
  means : Array[Array[Double]],
  covar : Array[Array[Double]],
  min_covar~ : Double = 1.0e-7,
) -> Result[Array[Array[Double]], HmmError] {
  let n_comp = means.length()
  let full_covs : Array[Array[Array[Double]]] = Array::makei(n_comp, fn(_) {
    covar
  })
  log_mvn_density_full(obs, means, full_covs, min_covar~)
}

///|
/// Compute the stationary distribution `pi` satisfying `pi^T A = pi^T` and `sum(pi) = 1`
/// for a row-stochastic transition matrix `A`.
/// Solves the augmented linear system via partial-pivoting Gaussian elimination, with
/// damped power-iteration fallback for reducible or periodic chains.
pub fn compute_stationary_distribution(
  transmat : Array[Array[Double]],
) -> Result[Array[Double], HmmError] {
  let n = transmat.length()
  if n == 0 {
    return Err(InvalidDimension("transmat must be non-empty"))
  }
  for i in 0..<n {
    if transmat[i].length() != n {
      return Err(InvalidDimension("transmat must be a square matrix"))
    }
    for j in 0..<n {
      let v = transmat[i][j]
      if !is_finite(v) || v < -1.0e-12 {
        return Err(
          InvalidProbability("transmat entries must be finite and non-negative"),
        )
      }
    }
  }
  if n == 1 {
    return Ok([1.0])
  }
  // Build (A^T - I) with last equation replaced by sum_j pi_j = 1
  let a : Array[Array[Double]] = Array::makei(n, fn(i) {
    Array::makei(n, fn(j) {
      if i == n - 1 {
        1.0
      } else {
        transmat[j][i] - (if i == j { 1.0 } else { 0.0 })
      }
    })
  })
  let b = Array::make(n, 0.0)
  b[n - 1] = 1.0

  // Gaussian elimination with partial pivoting
  let mut singular = false
  for col in 0..<n {
    let mut piv = col
    let mut max_abs = a[col][col].abs()
    for row in (col + 1)..<n {
      let v = a[row][col].abs()
      if v > max_abs {
        max_abs = v
        piv = row
      }
    }
    if max_abs < 1.0e-13 {
      singular = true
      break
    }
    if piv != col {
      let tmp_row = a[col]
      a[col] = a[piv]
      a[piv] = tmp_row
      let tmp_b = b[col]
      b[col] = b[piv]
      b[piv] = tmp_b
    }
    for row in (col + 1)..<n {
      let factor = a[row][col] / a[col][col]
      for k in col..<n {
        a[row][k] = a[row][k] - factor * a[col][k]
      }
      b[row] = b[row] - factor * b[col]
    }
  }

  if !singular {
    let x = Array::make(n, 0.0)
    for rev in 0..<n {
      let i = n - 1 - rev
      let mut sum = b[i]
      for k in (i + 1)..<n {
        sum -= a[i][k] * x[k]
      }
      x[i] = sum / a[i][i]
    }
    let mut valid = true
    for i in 0..<n {
      if !is_finite(x[i]) || x[i] < -1.0e-9 {
        valid = false
      } else if x[i] < 0.0 {
        x[i] = 0.0
      }
    }
    if valid && normalize_inplace(x) {
      return Ok(x)
    }
  }

  // Fallback: damped power iteration (converges even for periodic chains)
  let mut pi = Array::make(n, 1.0 / n.to_double())
  for _ in 0..<500 {
    let next = Array::make(n, 0.0)
    for i in 0..<n {
      for j in 0..<n {
        next[j] += pi[i] * transmat[i][j]
      }
    }
    let mut diff = 0.0
    for j in 0..<n {
      let blended = 0.5 * pi[j] + 0.5 * next[j]
      diff += (blended - pi[j]).abs()
      next[j] = blended
    }
    ignore(normalize_inplace(next))
    pi = next
    if diff < 1.0e-13 {
      break
    }
  }
  Ok(pi)
}

///|
/// Deterministic SplitMix64 pseudorandom number generator with Box-Muller normals,
/// categorical/Poisson/MVN sampling, and K-means++ initialization.
/// Produces bit-identical sequences across JS, Wasm-GC, and Native backends.
pub struct Rng {
  mut state : UInt64
  mut has_spare_normal : Bool
  mut spare_normal : Double
}

///|
/// Create a new deterministic `Rng` seeded with `seed`.
pub fn Rng::new(seed : UInt64) -> Rng {
  { state: seed, has_spare_normal: false, spare_normal: 0.0, }
}

///|
/// Advance SplitMix64 state and return the next 64-bit unsigned integer.
pub fn Rng::next_u64(self : Rng) -> UInt64 {
  self.state = self.state + 0x9e3779b97f4a7c15UL
  let mut z = self.state
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9UL
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebUL
  z ^ (z >> 31)
}

///|
/// Draw a uniform `Double` in `[0.0, 1.0)` with 53 bits of precision.
pub fn Rng::next_uniform(self : Rng) -> Double {
  let u53 = self.next_u64() >> 11
  u53.to_double() * (1.0 / 9007199254740992.0)
}

///|
/// Draw a standard normal `N(0, 1)` variate via deterministic Box-Muller transform.
pub fn Rng::next_normal(self : Rng) -> Double {
  if self.has_spare_normal {
    self.has_spare_normal = false
    return self.spare_normal
  }
  let u1 = self.next_uniform().max(1.0e-300)
  let u2 = self.next_uniform()
  let r = (-2.0 * @math.ln(u1)).sqrt()
  let theta = 2.0 * @math.PI * u2
  self.spare_normal = r * @math.sin(theta)
  self.has_spare_normal = true
  r * @math.cos(theta)
}

///|
/// Draw an index from a discrete probability distribution `probs` (summing to 1).
pub fn Rng::sample_categorical(self : Rng, probs : Array[Double]) -> Int32 {
  if probs.is_empty() {
    return 0
  }
  let u = self.next_uniform()
  let mut cdf = 0.0
  for i in 0..<probs.length() {
    cdf += probs[i]
    if u < cdf {
      return i
    }
  }
  probs.length() - 1
}

///|
/// Draw a Poisson(`lambda`) non-negative integer count.
/// Uses Knuth's exact method for `lambda < 30` and Hörmann's PTRS transformed
/// rejection method for `lambda >= 30`.
pub fn Rng::sample_poisson(self : Rng, lambda : Double) -> Int32 {
  if lambda <= 0.0 || !is_finite(lambda) {
    return 0
  }
  if lambda < 30.0 {
    let limit = @math.exp(-lambda)
    let mut k = 0
    let mut p = 1.0
    while true {
      k += 1
      p *= self.next_uniform()
      if p <= limit {
        return k - 1
      }
    }
    return 0
  }
  // Hörmann (1993) PTRS transformed rejection algorithm for lambda >= 30
  let slam = lambda.sqrt()
  let loglam = @math.ln(lambda)
  let b = 0.931 + 2.53 * slam
  let a = -0.059 + 0.02483 * b
  let inv_alpha = 1.1239 + 1.1328 / (b - 3.4)
  let v_r = 0.9277 - 3.6224 / (b - 2.0)
  for _ in 0..<100000 {
    let u = self.next_uniform() - 0.5
    let v = self.next_uniform()
    let us = 0.5 - u.abs()
    let k = @double.floor((2.0 * a / us + b) * u + lambda + 0.43).to_int()
    if k < 0 {
      continue
    }
    if us >= 0.07 && v <= v_r {
      return k
    }
    if us < 0.013 && v > us {
      continue
    }
    let lhs = @math.ln(v * inv_alpha / (a / (us * us) + b))
    let rhs = -lambda + k.to_double() * loglam - log_factorial(k)
    if lhs <= rhs {
      return k
    }
  }
  @double.round(lambda).to_int()
}

///|
/// Draw a multivariate normal vector `mean + chol_lower * z` with `z ~ N(0, I)`.
pub fn Rng::sample_mvn(
  self : Rng,
  mean : Array[Double],
  chol_lower : Array[Array[Double]],
) -> Array[Double] {
  let d = mean.length()
  let z = Array::makei(d, fn(_) { self.next_normal() })
  let out = Array::make(d, 0.0)
  for i in 0..<d {
    let mut acc = mean[i]
    for j in 0..<=i {
      acc += chol_lower[i][j] * z[j]
    }
    out[i] = acc
  }
  out
}

///|
/// Squared Euclidean distance between two feature vectors.
fn sq_dist(a : Array[Double], b : Array[Double]) -> Double {
  let mut s = 0.0
  for i in 0..<a.length() {
    let d = a[i] - b[i]
    s += d * d
  }
  s
}

///|
/// Deterministic K-means++ initialization followed by Lloyd iterations.
/// Returns `k` centroids of dimension `n_features`.
pub fn kmeans_pp(
  obs : Array[Array[Double]],
  k : Int32,
  rng : Rng,
  max_iter~ : Int32 = 30,
) -> Array[Array[Double]] {
  let n = obs.length()
  if n == 0 || k <= 0 || obs[0].is_empty() {
    return []
  }
  let d = obs[0].length()
  let centroids : Array[Array[Double]] = []
  // 1. Pick first centroid uniformly
  let first_idx = (rng.next_u64() % n.to_uint64()).to_int()
  centroids.push(obs[first_idx].copy())
  // 2. K-means++ D^2 weighted selection for remaining centroids
  while centroids.length() < k {
    let dists = Array::make(n, 0.0)
    let mut total = 0.0
    for i in 0..<n {
      let mut best = @double.infinity
      for c in centroids {
        let dd = sq_dist(obs[i], c)
        if dd < best {
          best = dd
        }
      }
      dists[i] = best
      total += best
    }
    if total <= 0.0 {
      let idx = centroids.length() % n
      centroids.push(obs[idx].copy())
    } else {
      let target = rng.next_uniform() * total
      let mut acc = 0.0
      let mut chosen = n - 1
      for i in 0..<n {
        acc += dists[i]
        if acc >= target {
          chosen = i
          break
        }
      }
      centroids.push(obs[chosen].copy())
    }
  }
  // 3. Lloyd refinement
  let labels = Array::make(n, 0)
  for _ in 0..<max_iter {
    let mut changed = false
    for i in 0..<n {
      let mut best_c = 0
      let mut best_d = sq_dist(obs[i], centroids[0])
      for c in 1..<k {
        let dd = sq_dist(obs[i], centroids[c])
        if dd < best_d {
          best_d = dd
          best_c = c
        }
      }
      if labels[i] != best_c {
        labels[i] = best_c
        changed = true
      }
    }
    if !changed {
      break
    }
    let sums : Array[Array[Double]] = Array::makei(k, fn(_) {
      Array::make(d, 0.0)
    })
    let counts = Array::make(k, 0)
    for i in 0..<n {
      let c = labels[i]
      counts[c] += 1
      for f in 0..<d {
        sums[c][f] += obs[i][f]
      }
    }
    for c in 0..<k {
      if counts[c] > 0 {
        let inv = 1.0 / counts[c].to_double()
        for f in 0..<d {
          centroids[c][f] = sums[c][f] * inv
        }
      }
    }
  }
  centroids
}

///|
/// Compute empirical covariance matrix of `obs` (`T x D`) with `+ min_covar * I`.
pub fn empirical_covariance(
  obs : Array[Array[Double]],
  min_covar : Double,
) -> Array[Array[Double]] {
  let n = obs.length()
  if n == 0 || obs[0].is_empty() {
    return []
  }
  let d = obs[0].length()
  let mean = Array::make(d, 0.0)
  for row in obs {
    for f in 0..<d {
      mean[f] += row[f]
    }
  }
  for f in 0..<d {
    mean[f] = mean[f] / n.to_double()
  }
  let cov : Array[Array[Double]] = Array::makei(d, fn(_) { Array::make(d, 0.0) })
  let denom = if n > 1 { (n - 1).to_double() } else { 1.0 }
  for row in obs {
    for i in 0..<d {
      let di = row[i] - mean[i]
      for j in i..<d {
        cov[i][j] += di * (row[j] - mean[j])
      }
    }
  }
  for i in 0..<d {
    for j in i..<d {
      let v = cov[i][j] / denom
      cov[i][j] = v
      cov[j][i] = v
    }
    cov[i][i] = cov[i][i] + min_covar
  }
  cov
}

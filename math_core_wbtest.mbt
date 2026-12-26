///|
fn assert_near(actual : Double, expected : Double, tol : Double) -> Unit raise {
  let diff = (actual - expected).abs()
  if diff > tol || actual.is_nan() {
    fail(
      "expected " +
      expected.to_string() +
      " +/- " +
      tol.to_string() +
      ", got " +
      actual.to_string() +
      " (diff=" +
      diff.to_string() +
      ")",
    )
  }
}

///|
test "wb logsumexp and log_normalize numerical stability under extreme shift" {
  // Values that would underflow exp(-1000) to 0 without shift
  let xs = [-1000.0, -1000.0, -1001.0]
  let expected = -1000.0 + @math.ln(2.0 + @math.exp(-1.0))
  assert_near(logsumexp(xs), expected, 1.0e-12)

  // Values that would overflow exp(+1000) without shift
  let big = [1000.0, 1000.0]
  assert_near(logsumexp(big), 1000.0 + @math.ln(2.0), 1.0e-12)

  // All -infinity stays -infinity without NaN
  assert_eq(
    logsumexp([@double.neg_infinity, @double.neg_infinity]),
    @double.neg_infinity,
  )
  assert_eq(
    logaddexp(@double.neg_infinity, @double.neg_infinity),
    @double.neg_infinity,
  )
  assert_near(logaddexp(@double.neg_infinity, -3.5), -3.5, 1.0e-15)

  // log_normalize produces probabilities summing to 1.0
  let norm = log_normalize([-500.0, -501.0, -502.0])
  let mut sum_p = 0.0
  for v in norm {
    sum_p += @math.exp(v)
  }
  assert_near(sum_p, 1.0, 1.0e-14)
}

///|
test "wb lgamma and log_factorial exactness across small and large counts" {
  // Gamma(0.5) = sqrt(pi)
  assert_near(lgamma(0.5), 0.5 * @math.ln(@math.PI), 1.0e-13)
  // Gamma(1) = Gamma(2) = 1 -> log = 0
  assert_near(lgamma(1.0), 0.0, 1.0e-13)
  assert_near(lgamma(2.0), 0.0, 1.0e-13)
  // log(0!) = 0, log(5!) = ln(120), log(20!) exact, log(100!) vs Stirling recurrence
  assert_near(log_factorial(0), 0.0, 1.0e-15)
  assert_near(log_factorial(5), @math.ln(120.0), 1.0e-14)
  // Check continuity across table boundary k=20 -> k=21
  assert_near(log_factorial(21) - log_factorial(20), @math.ln(21.0), 1.0e-13)
  // Exact recurrence: log(100!) = sum_{i=1}^{100} ln(i)
  let mut exact_100 = 0.0
  for i in 1..<=100 {
    exact_100 += @math.ln(i.to_double())
  }
  assert_near(log_factorial(100), exact_100, 1.0e-11)
}

///|
test "wb cholesky, spd_logdet_and_inv reconstruction and non-spd rejection" {
  let a = [[4.0, 1.2, -0.6], [1.2, 3.0, 0.5], [-0.6, 0.5, 2.5]]
  let l = cholesky_lower(a).unwrap()
  // Verify L * L^T == A
  for i in 0..<3 {
    for j in 0..<3 {
      let mut prod = 0.0
      for k in 0..<3 {
        prod += l[i][k] * l[j][k]
      }
      assert_near(prod, a[i][j], 1.0e-13)
    }
  }
  // Verify A * A^-1 == I and det via 3x3 cofactor formula
  let (log_det, inv) = spd_logdet_and_inv(a).unwrap()
  let det_exact = 4.0 * (3.0 * 2.5 - 0.5 * 0.5) -
    1.2 * (1.2 * 2.5 - 0.5 * -0.6) +
    -0.6 * (1.2 * 0.5 - 3.0 * -0.6)
  assert_near(log_det, @math.ln(det_exact), 1.0e-13)
  for i in 0..<3 {
    for j in 0..<3 {
      let mut prod = 0.0
      for k in 0..<3 {
        prod += a[i][k] * inv[k][j]
      }
      assert_near(prod, if i == j { 1.0 } else { 0.0 }, 1.0e-13)
    }
  }
  // Reject non-SPD and asymmetric matrices
  assert_true(cholesky_lower([[1.0, 2.0], [2.0, 1.0]]) is Err(_))
  assert_true(cholesky_lower([[1.0, 0.5], [0.0, 1.0]]) is Err(_))
}

///|
test "wb stationary distribution left-eigenvector identity" {
  let a = [[0.7, 0.2, 0.1], [0.1, 0.6, 0.3], [0.2, 0.3, 0.5]]
  let pi = compute_stationary_distribution(a).unwrap()
  let mut sum = 0.0
  for v in pi {
    sum += v
  }
  assert_near(sum, 1.0, 1.0e-13)
  for j in 0..<3 {
    let mut lhs = 0.0
    for i in 0..<3 {
      lhs += pi[i] * a[i][j]
    }
    assert_near(lhs, pi[j], 1.0e-12)
  }
  // Periodic 2-state swap chain handled via damped power fallback
  let periodic = [[0.0, 1.0], [1.0, 0.0]]
  let pi_p = compute_stationary_distribution(periodic).unwrap()
  assert_near(pi_p[0], 0.5, 1.0e-12)
  assert_near(pi_p[1], 0.5, 1.0e-12)
}

///|
test "wb forward-backward exactness, posterior & xi conservation, and viterbi" {
  let start = [0.6, 0.4]
  let trans = [[0.7, 0.3], [0.4, 0.6]]
  // log emission probs for 4 time steps
  let em = [
    [@math.ln(0.5), @math.ln(0.1)],
    [@math.ln(0.4), @math.ln(0.3)],
    [@math.ln(0.1), @math.ln(0.6)],
    [@math.ln(0.1), @math.ln(0.6)],
  ]
  let fwd = forward_log(start, trans, em).unwrap()
  let bwd = backward_log(trans, em).unwrap()
  let bwd_ll = backward_total_logprob(start, em, bwd)
  assert_near(fwd.log_prob, bwd_ll, 1.0e-13)

  // Brute-force enumerate all 2^4 = 16 state paths to verify exact log P(X) and Viterbi!
  let mut total_p = 0.0
  let mut best_p = -1.0
  let mut best_path = [0, 0, 0, 0]
  for mask in 0..<16 {
    let z0 = (mask >> 3) & 1
    let z1 = (mask >> 2) & 1
    let z2 = (mask >> 1) & 1
    let z3 = mask & 1
    let p = start[z0] *
      @math.exp(em[0][z0]) *
      trans[z0][z1] *
      @math.exp(em[1][z1]) *
      trans[z1][z2] *
      @math.exp(em[2][z2]) *
      trans[z2][z3] *
      @math.exp(em[3][z3])
    total_p += p
    if p > best_p {
      best_p = p
      best_path = [z0, z1, z2, z3]
    }
  }
  assert_near(fwd.log_prob, @math.ln(total_p), 1.0e-13)

  let post = compute_posteriors_log(fwd.fwd_lattice, bwd)
  for t in 0..<4 {
    assert_near(post[t][0] + post[t][1], 1.0, 1.0e-14)
  }
  let (xi_sum, max_xi_err) = compute_xi_sum_log(
    fwd.fwd_lattice,
    trans,
    bwd,
    em,
    post,
  )
  assert_true(max_xi_err < 1.0e-13)
  let mut xi_total = 0.0
  for i in 0..<2 {
    for j in 0..<2 {
      xi_total += xi_sum[i][j]
    }
  }
  // Sum of xi over t=0..T-2 equals T - 1 = 3.0
  assert_near(xi_total, 3.0, 1.0e-12)

  let vit = viterbi_log(start, trans, em).unwrap()
  assert_eq(vit.states, best_path)
  assert_near(vit.log_prob, @math.ln(best_p), 1.0e-13)
}

///|
test "wb rng determinism and poisson sampling moments (small & large lambda)" {
  let r1 = Rng::new(12345UL)
  let r2 = Rng::new(12345UL)
  for _ in 0..<20 {
    assert_eq(r1.next_u64(), r2.next_u64())
  }
  // Small lambda (Knuth): lambda = 4.5
  let rp1 = Rng::new(77UL)
  let mut sum1 = 0.0
  for _ in 0..<4000 {
    sum1 += rp1.sample_poisson(4.5).to_double()
  }
  assert_near(sum1 / 4000.0, 4.5, 0.15)
  // Large lambda (Hörmann PTRS): lambda = 50.0
  let rp2 = Rng::new(99UL)
  let mut sum2 = 0.0
  for _ in 0..<4000 {
    sum2 += rp2.sample_poisson(50.0).to_double()
  }
  assert_near(sum2 / 4000.0, 50.0, 0.5)
}

///|
test "wb ensure_spd_matrix recovers indefinite, singular, and extreme-jitter fallback matrices" {
  // 1. Rank-1 singular covariance (collinear features)
  let singular = [[1.0, 1.0], [1.0, 1.0]]
  let rec1 = ensure_spd_matrix(singular, 1.0e-3)
  assert_true(cholesky_lower(rec1) is Ok(_))

  // 2. Asymmetric indefinite matrix (off-diagonal dominates diagonal)
  let indef = [[1.0, 5.0], [4.9999999, 1.0]]
  let rec2 = ensure_spd_matrix(indef, 1.0e-3)
  assert_true(cholesky_lower(rec2) is Ok(_))

  // 3. Extreme indefinite matrix that exhausts all 12 escalating jitter steps
  //    and exercises the guaranteed diagonal SPD fallback cleanly
  let extreme = [[-1.0e9, 1.0e15], [1.0e15, -1.0e9]]
  let rec3 = ensure_spd_matrix(extreme, 1.0e-3)
  assert_true(cholesky_lower(rec3) is Ok(_))
  assert_eq(rec3[0][1], 0.0)
  assert_eq(rec3[1][0], 0.0)
  assert_true(rec3[0][0] >= 1.0e-3 && rec3[1][1] >= 1.0e-3)
}

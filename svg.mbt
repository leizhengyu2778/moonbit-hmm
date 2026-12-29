///|
fn xml_escape(s : String) -> String {
  let sb = StringBuilder()
  for c in s {
    match c {
      '&' => sb.write_string("&amp;")
      '<' => sb.write_string("&lt;")
      '>' => sb.write_string("&gt;")
      '"' => sb.write_string("&quot;")
      '\'' => sb.write_string("&#39;")
      _ => sb.write_char(c)
    }
  }
  sb.to_string()
}

///|
fn fmt2(v : Double) -> String {
  if !is_finite(v) {
    return if v.is_nan() { "NaN" } else if v < 0.0 { "-inf" } else { "inf" }
  }
  let rounded = @double.round(v * 100.0) / 100.0
  rounded.to_string()
}

///|
fn fmt1(v : Double) -> String {
  if !is_finite(v) {
    return "0"
  }
  let rounded = @double.round(v * 10.0) / 10.0
  rounded.to_string()
}

///|
/// Colorblind-friendly categorical state palette.
fn state_color(idx : Int32) -> String {
  let palette : Array[String] = [
    "#2563eb", "#d97706", "#059669", "#dc2626", "#7c3aed", "#0891b2", "#be185d",
    "#4f46e5",
  ]
  let safe = if idx < 0 { 0 } else { idx }
  palette[safe % palette.length()]
}

///|
/// Lighter pastel fill for Viterbi decoded state background bands.
fn state_band_color(idx : Int32) -> String {
  let palette : Array[String] = [
    "#dbeafe", "#fef3c7", "#d1fae5", "#fee2e2", "#ede9fe", "#cffafe", "#fce7f3",
    "#e0e7ff",
  ]
  let safe = if idx < 0 { 0 } else { idx }
  palette[safe % palette.length()]
}

///|
/// Render a self-contained, zero-dependency 3-panel SVG visualization for any HMM:
/// 1. Top-left: State transition graph with initial probabilities `pi_i`, self-loops,
///    and weighted directed edges (`A_ij >= 0.01`).
/// 2. Top-right: Baum-Welch EM log-likelihood convergence curve (or state occupancy bar
///    chart if no EM history is provided).
/// 3. Bottom: Observation signal overlaid on color-coded Viterbi decoded hidden-state
///    bands, legend, and audit certification badge.
pub fn render_hmm_svg(
  title : String,
  startprob : Array[Double],
  transmat : Array[Array[Double]],
  obs_signal : Array[Double],
  decoded_states : Array[Int32],
  state_labels~ : Array[String] = [],
  fit_history? : FitHistory,
  audit? : HmmAuditCertificate,
  width~ : Int32 = 1040,
  height~ : Int32 = 700,
) -> String {
  let w = width.max(640).to_double()
  let h = height.max(480).to_double()
  let nc = startprob.length().max(1)
  let labels = Array::makei(nc, fn(i) {
    if i < state_labels.length() {
      state_labels[i]
    } else {
      "S" + i.to_string()
    }
  })

  let sb = StringBuilder()
  sb.write_string(
    "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"" +
    w.to_int().to_string() +
    "\" height=\"" +
    h.to_int().to_string() +
    "\" viewBox=\"0 0 " +
    w.to_int().to_string() +
    " " +
    h.to_int().to_string() +
    "\">\n",
  )
  sb.write_string(
    "<defs><marker id=\"arrow\" viewBox=\"0 0 10 10\" refX=\"8\" refY=\"5\" markerWidth=\"6\" markerHeight=\"6\" orient=\"auto-start-reverse\"><path d=\"M 0 1 L 10 5 L 0 9 z\" fill=\"#475569\"/></marker></defs>\n",
  )
  // Background & header
  sb.write_string("<rect width=\"100%\" height=\"100%\" fill=\"#f8fafc\"/>\n")
  sb.write_string(
    "<rect x=\"0\" y=\"0\" width=\"" +
    w.to_int().to_string() +
    "\" height=\"52\" fill=\"#0f172a\"/>\n",
  )
  sb.write_string(
    "<text x=\"24\" y=\"33\" font-family=\"system-ui, -apple-system, sans-serif\" font-size=\"18\" font-weight=\"700\" fill=\"#f8fafc\">" +
    xml_escape(title) +
    "</text>\n",
  )
  match audit {
    Some(cert) => {
      let badge_bg = if cert.certified { "#15803d" } else { "#b91c1c" }
      let badge_txt = if cert.certified {
        "AUDIT CERTIFIED | LL=" +
        fmt1(cert.log_likelihood) +
        " | BIC=" +
        fmt1(cert.bic)
      } else {
        "AUDIT UNCERTIFIED"
      }
      let badge_w = 310.0
      let bx = w - badge_w - 20.0
      sb.write_string(
        "<rect x=\"" +
        fmt1(bx) +
        "\" y=\"12\" width=\"" +
        fmt1(badge_w) +
        "\" height=\"28\" rx=\"14\" fill=\"" +
        badge_bg +
        "\"/>\n",
      )
      sb.write_string(
        "<text x=\"" +
        fmt1(bx + badge_w * 0.5) +
        "\" y=\"30\" text-anchor=\"middle\" font-family=\"system-ui, sans-serif\" font-size=\"11.5\" font-weight=\"600\" fill=\"#ffffff\">" +
        xml_escape(badge_txt) +
        "</text>\n",
      )
    }
    None => ()
  }

  let pad = 20.0
  let top_y = 68.0
  let top_h = (h - 108.0) * 0.48
  let left_w = (w - 3.0 * pad) * 0.48
  let right_x = 2.0 * pad + left_w
  let right_w = w - right_x - pad
  let bot_y = top_y + top_h + pad
  let bot_h = h - bot_y - pad

  // =========================================================================
  // Panel 1: State Transition Diagram (Top-Left)
  // =========================================================================
  sb.write_string(
    "<rect x=\"" +
    fmt1(pad) +
    "\" y=\"" +
    fmt1(top_y) +
    "\" width=\"" +
    fmt1(left_w) +
    "\" height=\"" +
    fmt1(top_h) +
    "\" rx=\"10\" fill=\"#ffffff\" stroke=\"#cbd5e1\" stroke-width=\"1\"/>\n",
  )
  sb.write_string(
    "<text x=\"" +
    fmt1(pad + 16.0) +
    "\" y=\"" +
    fmt1(top_y + 24.0) +
    "\" font-family=\"system-ui, sans-serif\" font-size=\"13\" font-weight=\"700\" fill=\"#0f172a\">State Transition Graph (A_ij &amp; initial pi_i)</text>\n",
  )

  let cx = pad + left_w * 0.5
  let cy = top_y + 40.0 + (top_h - 48.0) * 0.55
  let orbit_r = if nc == 1 {
    0.0
  } else {
    (left_w.min(top_h - 90.0) * 0.27).max(46.0)
  }
  let node_r = 26.0
  let nx = Array::make(nc, cx)
  let ny = Array::make(nc, cy)
  for i in 0..<nc {
    let ang = -0.5 * @math.PI + 2.0 * @math.PI * i.to_double() / nc.to_double()
    nx[i] = cx + orbit_r * @math.cos(ang)
    ny[i] = cy + orbit_r * @math.sin(ang)
  }

  // Draw transition edges
  for i in 0..<nc {
    if i >= transmat.length() {
      continue
    }
    for j in 0..<nc {
      if j >= transmat[i].length() {
        continue
      }
      let prob = transmat[i][j]
      if prob < 0.01 {
        continue
      }
      let sw = 1.0 + 3.0 * prob
      if i == j {
        // Self-loop oriented away from graph center
        let dx = nx[i] - cx
        let dy = ny[i] - cy
        let norm = (dx * dx + dy * dy).sqrt()
        let ux = if norm > 1.0e-6 { dx / norm } else { 0.0 }
        let uy = if norm > 1.0e-6 { dy / norm } else { -1.0 }
        let px = -uy
        let py = ux
        let sx = nx[i] + node_r * (0.85 * ux + 0.5 * px)
        let sy = ny[i] + node_r * (0.85 * uy + 0.5 * py)
        let ex = nx[i] + node_r * (0.85 * ux - 0.5 * px)
        let ey = ny[i] + node_r * (0.85 * uy - 0.5 * py)
        let c1x = nx[i] + (node_r + 28.0) * (ux + 0.55 * px)
        let c1y = ny[i] + (node_r + 28.0) * (uy + 0.55 * py)
        let c2x = nx[i] + (node_r + 28.0) * (ux - 0.55 * px)
        let c2y = ny[i] + (node_r + 28.0) * (uy - 0.55 * py)
        sb.write_string(
          "<path d=\"M " +
          fmt1(sx) +
          " " +
          fmt1(sy) +
          " C " +
          fmt1(c1x) +
          " " +
          fmt1(c1y) +
          ", " +
          fmt1(c2x) +
          " " +
          fmt1(c2y) +
          ", " +
          fmt1(ex) +
          " " +
          fmt1(ey) +
          "\" fill=\"none\" stroke=\"#64748b\" stroke-width=\"" +
          fmt2(sw) +
          "\" marker-end=\"url(#arrow)\"/>\n",
        )
        let lx = nx[i] + (node_r + 28.0) * ux
        let ly = ny[i] + (node_r + 28.0) * uy
        sb.write_string(
          "<text x=\"" +
          fmt1(lx) +
          "\" y=\"" +
          fmt1(ly) +
          "\" text-anchor=\"middle\" font-family=\"monospace\" font-size=\"10\" fill=\"#334155\">" +
          fmt2(prob) +
          "</text>\n",
        )
      } else {
        let dx = nx[j] - nx[i]
        let dy = ny[j] - ny[i]
        let dist = (dx * dx + dy * dy).sqrt().max(1.0)
        let ux = dx / dist
        let uy = dy / dist
        let px = -uy
        let py = ux
        let curve = 20.0
        let sx = nx[i] + ux * (node_r + 2.0) + px * 5.0
        let sy = ny[i] + uy * (node_r + 2.0) + py * 5.0
        let ex = nx[j] - ux * (node_r + 6.0) + px * 5.0
        let ey = ny[j] - uy * (node_r + 6.0) + py * 5.0
        let mx = 0.5 * (sx + ex) + px * curve
        let my = 0.5 * (sy + ey) + py * curve
        sb.write_string(
          "<path d=\"M " +
          fmt1(sx) +
          " " +
          fmt1(sy) +
          " Q " +
          fmt1(mx) +
          " " +
          fmt1(my) +
          ", " +
          fmt1(ex) +
          " " +
          fmt1(ey) +
          "\" fill=\"none\" stroke=\"#64748b\" stroke-width=\"" +
          fmt2(sw) +
          "\" marker-end=\"url(#arrow)\"/>\n",
        )
        let lx = 0.25 * sx + 0.5 * mx + 0.25 * ex + px * 8.0
        let ly = 0.25 * sy + 0.5 * my + 0.25 * ey + py * 8.0
        sb.write_string(
          "<text x=\"" +
          fmt1(lx) +
          "\" y=\"" +
          fmt1(ly) +
          "\" text-anchor=\"middle\" font-family=\"monospace\" font-size=\"10\" fill=\"#334155\">" +
          fmt2(prob) +
          "</text>\n",
        )
      }
    }
  }

  // Draw state circles
  for i in 0..<nc {
    let col = state_color(i)
    sb.write_string(
      "<circle cx=\"" +
      fmt1(nx[i]) +
      "\" cy=\"" +
      fmt1(ny[i]) +
      "\" r=\"" +
      fmt1(node_r) +
      "\" fill=\"" +
      col +
      "\" stroke=\"#0f172a\" stroke-width=\"1.5\"/>\n",
    )
    sb.write_string(
      "<text x=\"" +
      fmt1(nx[i]) +
      "\" y=\"" +
      fmt1(ny[i] - 2.0) +
      "\" text-anchor=\"middle\" font-family=\"system-ui, sans-serif\" font-size=\"11\" font-weight=\"700\" fill=\"#ffffff\">" +
      xml_escape(labels[i]) +
      "</text>\n",
    )
    let pi_val = if i < startprob.length() { startprob[i] } else { 0.0 }
    sb.write_string(
      "<text x=\"" +
      fmt1(nx[i]) +
      "\" y=\"" +
      fmt1(ny[i] + 12.0) +
      "\" text-anchor=\"middle\" font-family=\"monospace\" font-size=\"9.5\" fill=\"#e2e8f0\">pi=" +
      fmt2(pi_val) +
      "</text>\n",
    )
  }

  // =========================================================================
  // Panel 2: EM Log-Likelihood Convergence Curve OR Decoded Occupancy (Top-Right)
  // =========================================================================
  sb.write_string(
    "<rect x=\"" +
    fmt1(right_x) +
    "\" y=\"" +
    fmt1(top_y) +
    "\" width=\"" +
    fmt1(right_w) +
    "\" height=\"" +
    fmt1(top_h) +
    "\" rx=\"10\" fill=\"#ffffff\" stroke=\"#cbd5e1\" stroke-width=\"1\"/>\n",
  )

  let plot_x = right_x + 58.0
  let plot_y = top_y + 42.0
  let plot_w = right_w - 82.0
  let plot_h = top_h - 76.0

  match fit_history {
    Some(hist) if !hist.log_likelihoods.is_empty() &&
      is_finite(hist.final_log_prob) => {
      let pts : Array[Double] = []
      for v in hist.log_likelihoods {
        if is_finite(v) {
          pts.push(v)
        }
      }
      pts.push(hist.final_log_prob)
      let status_txt = if hist.monotone {
        "EM Log-Likelihood Convergence (Monotone)"
      } else {
        "EM Log-Likelihood Convergence"
      }
      sb.write_string(
        "<text x=\"" +
        fmt1(right_x + 16.0) +
        "\" y=\"" +
        fmt1(top_y + 24.0) +
        "\" font-family=\"system-ui, sans-serif\" font-size=\"13\" font-weight=\"700\" fill=\"#0f172a\">" +
        status_txt +
        "</text>\n",
      )
      let mut min_ll = pts[0]
      let mut max_ll = pts[0]
      for v in pts {
        if v < min_ll {
          min_ll = v
        }
        if v > max_ll {
          max_ll = v
        }
      }
      let span = (max_ll - min_ll).max(1.0e-6)
      // Grid & axes
      sb.write_string(
        "<line x1=\"" +
        fmt1(plot_x) +
        "\" y1=\"" +
        fmt1(plot_y) +
        "\" x2=\"" +
        fmt1(plot_x) +
        "\" y2=\"" +
        fmt1(plot_y + plot_h) +
        "\" stroke=\"#94a3b8\" stroke-width=\"1\"/>\n",
      )
      sb.write_string(
        "<line x1=\"" +
        fmt1(plot_x) +
        "\" y1=\"" +
        fmt1(plot_y + plot_h) +
        "\" x2=\"" +
        fmt1(plot_x + plot_w) +
        "\" y2=\"" +
        fmt1(plot_y + plot_h) +
        "\" stroke=\"#94a3b8\" stroke-width=\"1\"/>\n",
      )
      sb.write_string(
        "<text x=\"" +
        fmt1(plot_x - 6.0) +
        "\" y=\"" +
        fmt1(plot_y + 4.0) +
        "\" text-anchor=\"end\" font-family=\"monospace\" font-size=\"10\" fill=\"#475569\">" +
        fmt1(max_ll) +
        "</text>\n",
      )
      sb.write_string(
        "<text x=\"" +
        fmt1(plot_x - 6.0) +
        "\" y=\"" +
        fmt1(plot_y + plot_h) +
        "\" text-anchor=\"end\" font-family=\"monospace\" font-size=\"10\" fill=\"#475569\">" +
        fmt1(min_ll) +
        "</text>\n",
      )
      let poly = StringBuilder()
      let n_pts = pts.length()
      for k in 0..<n_pts {
        let px = if n_pts == 1 {
          plot_x + plot_w * 0.5
        } else {
          plot_x + plot_w * k.to_double() / (n_pts - 1).to_double()
        }
        let py = plot_y + plot_h * (1.0 - (pts[k] - min_ll) / span)
        if k > 0 {
          poly.write_char(' ')
        }
        poly.write_string(fmt1(px) + "," + fmt1(py))
      }
      sb.write_string(
        "<polyline fill=\"none\" stroke=\"#2563eb\" stroke-width=\"2.4\" points=\"" +
        poly.to_string() +
        "\"/>\n",
      )
      sb.write_string(
        "<text x=\"" +
        fmt1(plot_x + plot_w) +
        "\" y=\"" +
        fmt1(plot_y + plot_h + 18.0) +
        "\" text-anchor=\"end\" font-family=\"monospace\" font-size=\"10\" fill=\"#475569\">iters=" +
        hist.iterations.to_string() +
        " | final LL=" +
        fmt2(hist.final_log_prob) +
        "</text>\n",
      )
    }
    _ => {
      // Fallback panel: decoded hidden state occupancy bars
      sb.write_string(
        "<text x=\"" +
        fmt1(right_x + 16.0) +
        "\" y=\"" +
        fmt1(top_y + 24.0) +
        "\" font-family=\"system-ui, sans-serif\" font-size=\"13\" font-weight=\"700\" fill=\"#0f172a\">Decoded State Occupancy</text>\n",
      )
      let counts = Array::make(nc, 0)
      for s in decoded_states {
        if s >= 0 && s < nc {
          counts[s] += 1
        }
      }
      let total = decoded_states.length().max(1).to_double()
      let bar_slot = plot_h / nc.to_double()
      for i in 0..<nc {
        let frac = counts[i].to_double() / total
        let by = plot_y + i.to_double() * bar_slot + 6.0
        let bh = (bar_slot - 14.0).max(12.0)
        let bw = plot_w * frac
        sb.write_string(
          "<rect x=\"" +
          fmt1(plot_x) +
          "\" y=\"" +
          fmt1(by) +
          "\" width=\"" +
          fmt1(bw) +
          "\" height=\"" +
          fmt1(bh) +
          "\" rx=\"4\" fill=\"" +
          state_color(i) +
          "\"/>\n",
        )
        sb.write_string(
          "<text x=\"" +
          fmt1(plot_x - 6.0) +
          "\" y=\"" +
          fmt1(by + bh * 0.65) +
          "\" text-anchor=\"end\" font-family=\"system-ui, sans-serif\" font-size=\"11\" fill=\"#334155\">" +
          xml_escape(labels[i]) +
          "</text>\n",
        )
        sb.write_string(
          "<text x=\"" +
          fmt1(plot_x + bw + 6.0) +
          "\" y=\"" +
          fmt1(by + bh * 0.65) +
          "\" font-family=\"monospace\" font-size=\"10.5\" fill=\"#0f172a\">" +
          fmt1(frac * 100.0) +
          "%</text>\n",
        )
      }
    }
  }

  // =========================================================================
  // Panel 3: Observation Sequence + Viterbi Decoded State Ribbon (Bottom)
  // =========================================================================
  let bot_w = w - 2.0 * pad
  sb.write_string(
    "<rect x=\"" +
    fmt1(pad) +
    "\" y=\"" +
    fmt1(bot_y) +
    "\" width=\"" +
    fmt1(bot_w) +
    "\" height=\"" +
    fmt1(bot_h) +
    "\" rx=\"10\" fill=\"#ffffff\" stroke=\"#cbd5e1\" stroke-width=\"1\"/>\n",
  )
  sb.write_string(
    "<text x=\"" +
    fmt1(pad + 16.0) +
    "\" y=\"" +
    fmt1(bot_y + 24.0) +
    "\" font-family=\"system-ui, sans-serif\" font-size=\"13\" font-weight=\"700\" fill=\"#0f172a\">Observation Sequence &amp; Viterbi Decoded State Bands (T=" +
    obs_signal.length().to_string() +
    ")</text>\n",
  )

  // Legend along top-right of bottom panel (adaptive spacing to prevent title overlap)
  let legend_avail = (bot_w * 0.45).max(160.0)
  let legend_step = (legend_avail / nc.to_double()).min(86.0).max(48.0)
  let mut lx = pad + bot_w - 16.0
  for rev in 0..<nc {
    let i = nc - 1 - rev
    lx -= legend_step
    sb.write_string(
      "<rect x=\"" +
      fmt1(lx) +
      "\" y=\"" +
      fmt1(bot_y + 13.0) +
      "\" width=\"12\" height=\"12\" rx=\"2\" fill=\"" +
      state_color(i) +
      "\"/>\n",
    )
    sb.write_string(
      "<text x=\"" +
      fmt1(lx + 16.0) +
      "\" y=\"" +
      fmt1(bot_y + 23.0) +
      "\" font-family=\"system-ui, sans-serif\" font-size=\"11\" fill=\"#334155\">" +
      xml_escape(labels[i]) +
      "</text>\n",
    )
  }

  let sx0 = pad + 54.0
  let sy0 = bot_y + 42.0
  let sw_plot = bot_w - 76.0
  let sh_plot = bot_h - 76.0
  let n_obs = obs_signal.length()
  if n_obs > 0 {
    let step_w = sw_plot / n_obs.to_double()
    // Merge contiguous state runs into clean SVG rects
    let n_st = decoded_states.length().min(n_obs)
    let mut run_start = 0
    while run_start < n_st {
      let st = decoded_states[run_start]
      let mut run_end = run_start + 1
      while run_end < n_st && decoded_states[run_end] == st {
        run_end += 1
      }
      let rx = sx0 + run_start.to_double() * step_w
      let rw = (run_end - run_start).to_double() * step_w
      sb.write_string(
        "<rect x=\"" +
        fmt1(rx) +
        "\" y=\"" +
        fmt1(sy0) +
        "\" width=\"" +
        fmt1(rw) +
        "\" height=\"" +
        fmt1(sh_plot) +
        "\" fill=\"" +
        state_band_color(st.max(0)) +
        "\"/>\n",
      )
      run_start = run_end
    }
    let mut min_y = @double.infinity
    let mut max_y = @double.neg_infinity
    for v in obs_signal {
      if is_finite(v) {
        if v < min_y {
          min_y = v
        }
        if v > max_y {
          max_y = v
        }
      }
    }
    if !is_finite(min_y) || !is_finite(max_y) {
      min_y = 0.0
      max_y = 1.0
    }
    let y_span = (max_y - min_y).max(1.0e-6)
    let poly = StringBuilder()
    let mut wrote_pt = false
    for t in 0..<n_obs {
      if !is_finite(obs_signal[t]) {
        continue
      }
      let px = sx0 + (t.to_double() + 0.5) * step_w
      let py = sy0 + sh_plot * (1.0 - (obs_signal[t] - min_y) / y_span)
      if wrote_pt {
        poly.write_char(' ')
      }
      poly.write_string(fmt1(px) + "," + fmt1(py))
      wrote_pt = true
    }
    sb.write_string(
      "<polyline fill=\"none\" stroke=\"#0f172a\" stroke-width=\"1.6\" points=\"" +
      poly.to_string() +
      "\"/>\n",
    )
    sb.write_string(
      "<rect x=\"" +
      fmt1(sx0) +
      "\" y=\"" +
      fmt1(sy0) +
      "\" width=\"" +
      fmt1(sw_plot) +
      "\" height=\"" +
      fmt1(sh_plot) +
      "\" fill=\"none\" stroke=\"#94a3b8\" stroke-width=\"1\"/>\n",
    )
    sb.write_string(
      "<text x=\"" +
      fmt1(sx0 - 6.0) +
      "\" y=\"" +
      fmt1(sy0 + 4.0) +
      "\" text-anchor=\"end\" font-family=\"monospace\" font-size=\"10\" fill=\"#475569\">" +
      fmt1(max_y) +
      "</text>\n",
    )
    sb.write_string(
      "<text x=\"" +
      fmt1(sx0 - 6.0) +
      "\" y=\"" +
      fmt1(sy0 + sh_plot) +
      "\" text-anchor=\"end\" font-family=\"monospace\" font-size=\"10\" fill=\"#475569\">" +
      fmt1(min_y) +
      "</text>\n",
    )
    sb.write_string(
      "<text x=\"" +
      fmt1(sx0) +
      "\" y=\"" +
      fmt1(sy0 + sh_plot + 16.0) +
      "\" font-family=\"monospace\" font-size=\"10\" fill=\"#475569\">t=0</text>\n",
    )
    sb.write_string(
      "<text x=\"" +
      fmt1(sx0 + sw_plot) +
      "\" y=\"" +
      fmt1(sy0 + sh_plot + 16.0) +
      "\" text-anchor=\"end\" font-family=\"monospace\" font-size=\"10\" fill=\"#475569\">t=" +
      (n_obs - 1).to_string() +
      "</text>\n",
    )
  }

  sb.write_string("</svg>\n")
  sb.to_string()
}

///|
/// Convenience renderer taking a `HmmWorkload`, decoded state path, optional `FitHistory`,
/// and optional `HmmAuditCertificate`. Extracts feature 0 as the plotted observation signal.
pub fn render_workload_svg(
  workload : HmmWorkload,
  decoded_states : Array[Int32],
  fit_history? : FitHistory,
  audit? : HmmAuditCertificate,
) -> String {
  let (sp, tm) = match workload.model {
    Categorical(m) => (m.startprob, m.transmat)
    Gaussian(m) => (m.startprob, m.transmat)
    Poisson(m) => (m.startprob, m.transmat)
    Gmm(m) => (m.startprob, m.transmat)
  }
  let sig : Array[Double] = match workload.observations {
    CategoricalObs(a) => Array::makei(a.length(), fn(i) { a[i].to_double() })
    ContinuousObs(a) =>
      Array::makei(a.length(), fn(i) {
        if a[i].is_empty() {
          0.0
        } else {
          a[i][0]
        }
      })
    CountObs(a) =>
      Array::makei(a.length(), fn(i) {
        if a[i].is_empty() {
          0.0
        } else {
          a[i][0].to_double()
        }
      })
  }
  render_hmm_svg(
    workload.title,
    sp,
    tm,
    sig,
    decoded_states,
    state_labels=workload.state_labels,
    fit_history?,
    audit?,
  )
}

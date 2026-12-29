#!/usr/bin/env python3
"""
Independent Clean-Room Python + NumPy + SciPy Verification Oracle, Optional Upstream
`hmmlearn` Cross-Verification, 3-Backend Parity Harness, and License Integrity Gate
for `leizhengyu2778/hmm` (`moonbit-hmm`).

Verifies:
1. Byte-for-byte OSI Apache-2.0 LICENSE integrity (SHA-256) and upstream hmmlearn NOTICE.
2. Exact 3-backend parity (JS, Wasm-GC, Native release binaries) across all 12 model
   configurations in `cmd/audit_suite`:
     - CategoricalHMM (multi-sequence lengths, Viterbi, MAP, causal filter, stationary, AIC/BIC, 5-step EM)
     - GaussianHMM (Full, Diag, Spherical, Tied; multi-sequence lengths, causal filter, 5-step EM)
     - PoissonHMM (2D counts incl. k > 20 Lanczos lgamma, causal filter, 5-step EM)
     - GMMHMM (ALL 4 covariances: Full, Diag, Spherical, Tied; 2 states x 2 mixtures x 2D, lengths, 5-step EM)
     - Real-World USGS Worldwide Major Earthquakes (1900-2006, T=107, 3-state PoissonHMM, 10-step EM)
     - Real-World Yellowstone Old Faithful Geyser (1985, T=272, 2D GaussianHMM Full, 10-step EM)
3. Independent clean-room NumPy/SciPy HMM reference implementation head-to-head against
   MoonBit outputs (log-likelihoods, posteriors, causal filtered probabilities, Viterbi, MAP,
   stationary, AIC/BIC, and Baum-Welch EM parameter recovery to < 1e-10).
4. Automatic head-to-head differential check against real upstream `hmmlearn.hmm`
   whenever `hmmlearn` is installed (enabled automatically in GitHub Actions CI).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import linalg, special, stats

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_APACHE_2_0_SHA256 = "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"


# =============================================================================
# 1. License & Notice Verification
# =============================================================================
def verify_license_and_notice() -> None:
    lic_path = ROOT / "LICENSE"
    notice_path = ROOT / "NOTICE"
    assert lic_path.is_file(), "Missing root LICENSE file"
    assert notice_path.is_file(), "Missing root NOTICE file"
    raw = lic_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    assert sha == OFFICIAL_APACHE_2_0_SHA256, (
        f"LICENSE SHA-256 mismatch: expected {OFFICIAL_APACHE_2_0_SHA256}, got {sha} (len={len(raw)})"
    )
    notice = notice_path.read_text(encoding="utf-8")
    assert "hmmlearn/hmmlearn" in notice and "BSD-3-Clause" in notice, (
        "NOTICE missing upstream hmmlearn BSD-3-Clause attribution"
    )
    print(f"PASS LICENSE verified verbatim OSI Apache-2.0 ({len(raw)}B, sha256={sha[:16]}...) + NOTICE")


# =============================================================================
# 2. Independent Clean-Room Python + NumPy + SciPy HMM Kernel
# =============================================================================
def safe_log(arr: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore"):
        return np.where(arr > 0.0, np.log(arr), -np.inf)


def split_seqs(x: np.ndarray, lengths: List[int] | None) -> List[np.ndarray]:
    if lengths is None:
        return [x]
    out, off = [], 0
    for ln in lengths:
        out.append(x[off : off + ln])
        off += ln
    return out


def py_forward_backward(
    startprob: np.ndarray, transmat: np.ndarray, log_em: np.ndarray
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    t_len, n = log_em.shape
    log_s = safe_log(startprob)
    log_a = safe_log(transmat)

    fwd = np.full((t_len, n), -np.inf, dtype=np.float64)
    fwd[0] = log_s + log_em[0]
    for t in range(1, t_len):
        for j in range(n):
            fwd[t, j] = special.logsumexp(fwd[t - 1] + log_a[:, j]) + log_em[t, j]
    ll = float(special.logsumexp(fwd[-1]))

    log_filt = fwd - special.logsumexp(fwd, axis=1, keepdims=True)
    filtered = np.exp(log_filt)

    bwd = np.zeros((t_len, n), dtype=np.float64)
    for t in range(t_len - 2, -1, -1):
        for i in range(n):
            bwd[t, i] = special.logsumexp(log_a[i] + log_em[t + 1] + bwd[t + 1])

    log_gamma = fwd + bwd
    log_gamma -= special.logsumexp(log_gamma, axis=1, keepdims=True)
    gamma = np.exp(log_gamma)

    xi_sum = np.zeros((n, n), dtype=np.float64)
    for t in range(t_len - 1):
        log_xi = fwd[t, :, None] + log_a + log_em[t + 1, None, :] + bwd[t + 1, None, :] - ll
        xi_sum += np.exp(log_xi)
    return ll, fwd, bwd, gamma, filtered, xi_sum


def py_viterbi(
    startprob: np.ndarray, transmat: np.ndarray, log_em: np.ndarray
) -> Tuple[float, List[int]]:
    t_len, n = log_em.shape
    log_s = safe_log(startprob)
    log_a = safe_log(transmat)
    dp = np.full((t_len, n), -np.inf, dtype=np.float64)
    bp = np.zeros((t_len, n), dtype=np.int64)
    dp[0] = log_s + log_em[0]
    for t in range(1, t_len):
        for j in range(n):
            scores = dp[t - 1] + log_a[:, j]
            best = int(np.argmax(scores))
            dp[t, j] = scores[best] + log_em[t, j]
            bp[t, j] = best
    last = int(np.argmax(dp[-1]))
    path = [0] * t_len
    path[-1] = last
    for t in range(t_len - 2, -1, -1):
        path[t] = int(bp[t + 1, path[t + 1]])
    return float(dp[-1, last]), path


def py_eval_and_em(
    kind: str,
    params: Dict[str, Any],
    obs: np.ndarray,
    lengths: List[int] | None,
    n_iter: int = 5,
) -> Dict[str, Any]:
    """Independent clean-room SciPy inference + n_iter Baum-Welch EM."""
    sp = np.array(params["startprob"], dtype=np.float64)
    tm = np.array(params["transmat"], dtype=np.float64)
    nc = len(sp)

    def frame_loglik(sub: np.ndarray, p: Dict[str, Any]) -> np.ndarray:
        if kind == "categorical":
            em = p["emissionprob"]
            return safe_log(em[:, sub].T)
        if kind.startswith("gaussian_") or kind == "old_faithful":
            cov_type = "full" if kind == "old_faithful" else kind.split("_")[1]
            means = p["means"]
            covars = p["covars"]
            d = means.shape[1]
            out = np.empty((len(sub), nc), dtype=np.float64)
            for c in range(nc):
                if cov_type == "full":
                    cov = covars[c]
                elif cov_type == "tied":
                    cov = covars
                elif cov_type == "diag":
                    cov = np.diag(covars[c])
                elif cov_type == "spherical":
                    cov = covars[c] * np.eye(d)
                else:
                    raise ValueError(cov_type)
                out[:, c] = stats.multivariate_normal.logpdf(sub, mean=means[c], cov=cov)
            return out
        if kind in ("poisson", "usgs_earthquakes"):
            lam = p["lambdas"]
            out = np.empty((len(sub), nc), dtype=np.float64)
            for c in range(nc):
                out[:, c] = stats.poisson.logpmf(sub, lam[c]).sum(axis=1)
            return out
        if kind.startswith("gmm_"):
            cov_type = kind.split("_")[1]
            w = p["weights"]
            means = p["means"]
            covars = p["covars"]
            nm = w.shape[1]
            d = means.shape[2]
            out = np.empty((len(sub), nc), dtype=np.float64)
            for c in range(nc):
                comp_lp = np.empty((len(sub), nm), dtype=np.float64)
                for m in range(nm):
                    if cov_type == "full":
                        cov = covars[c][m]
                    elif cov_type == "diag":
                        cov = np.diag(covars[c][m])
                    elif cov_type == "spherical":
                        cov = covars[c][m] * np.eye(d)
                    elif cov_type == "tied":
                        cov = covars[c]
                    else:
                        raise ValueError(cov_type)
                    comp_lp[:, m] = np.log(w[c, m]) + stats.multivariate_normal.logpdf(
                        sub, mean=means[c, m], cov=cov
                    )
                out[:, c] = special.logsumexp(comp_lp, axis=1)
            return out
        raise ValueError(kind)

    cur = {k: (np.array(v, dtype=np.float64) if isinstance(v, list) else v) for k, v in params.items()}

    # Initial inference
    seqs = split_seqs(obs, lengths)
    init_ll = 0.0
    init_posts = []
    init_filts = []
    vit_ll = 0.0
    vit_states: List[int] = []
    map_score = 0.0
    map_states: List[int] = []
    for sub in seqs:
        lem = frame_loglik(sub, cur)
        ll, _, _, post, filt, _ = py_forward_backward(cur["startprob"], cur["transmat"], lem)
        init_ll += ll
        init_posts.append(post)
        init_filts.append(filt)
        vll, vst = py_viterbi(cur["startprob"], cur["transmat"], lem)
        vit_ll += vll
        vit_states.extend(vst)
        map_score += float(np.max(post, axis=1).sum())
        map_states.extend(int(i) for i in np.argmax(post, axis=1))
    init_post_all = np.vstack(init_posts)
    init_filt_all = np.vstack(init_filts)

    # Exact stationary distribution via scipy.linalg.eig
    eigvals, eigvecs = linalg.eig(cur["transmat"].T)
    idx = int(np.argmin(np.abs(eigvals - 1.0)))
    pi = np.real(eigvecs[:, idx])
    pi = pi / pi.sum()

    # n_iter Baum-Welch EM
    lls = []
    for _ in range(n_iter):
        s_acc = np.zeros(nc)
        t_acc = np.zeros((nc, nc))
        posts_list = []
        iter_ll = 0.0
        for sub in seqs:
            lem = frame_loglik(sub, cur)
            ll, _, _, post, _, xi_s = py_forward_backward(cur["startprob"], cur["transmat"], lem)
            iter_ll += ll
            s_acc += post[0]
            t_acc += xi_s
            posts_list.append(post)
        lls.append(iter_ll)
        gamma_all = np.vstack(posts_list)

        cur["startprob"] = s_acc / s_acc.sum()
        cur["transmat"] = t_acc / t_acc.sum(axis=1, keepdims=True)
        post_sum = gamma_all.sum(axis=0)

        if kind == "categorical":
            nf = cur["emissionprob"].shape[1]
            obs_acc = np.zeros((nc, nf))
            for t_idx, sym in enumerate(obs):
                obs_acc[:, sym] += gamma_all[t_idx]
            cur["emissionprob"] = obs_acc / obs_acc.sum(axis=1, keepdims=True)
        elif kind.startswith("gaussian_") or kind == "old_faithful":
            cov_type = "full" if kind == "old_faithful" else kind.split("_")[1]
            new_m = (gamma_all.T @ obs) / post_sum[:, None]
            cur["means"] = new_m
            if cov_type == "full":
                covs = np.empty_like(cur["covars"])
                for c in range(nc):
                    diff = obs - new_m[c]
                    covs[c] = (diff.T * gamma_all[:, c]) @ diff / post_sum[c]
                cur["covars"] = covs
            elif cov_type == "tied":
                d = obs.shape[1]
                acc = np.zeros((d, d))
                for c in range(nc):
                    diff = obs - new_m[c]
                    acc += (diff.T * gamma_all[:, c]) @ diff
                cur["covars"] = acc / post_sum.sum()
            elif cov_type == "diag":
                covs = np.empty_like(cur["covars"])
                for c in range(nc):
                    diff = obs - new_m[c]
                    covs[c] = (gamma_all[:, c, None] * (diff ** 2)).sum(axis=0) / post_sum[c]
                cur["covars"] = covs
            elif cov_type == "spherical":
                covs = np.empty(nc)
                for c in range(nc):
                    diff = obs - new_m[c]
                    covs[c] = (gamma_all[:, c, None] * (diff ** 2)).sum() / (obs.shape[1] * post_sum[c])
                cur["covars"] = covs
        elif kind in ("poisson", "usgs_earthquakes"):
            cur["lambdas"] = (gamma_all.T @ obs) / post_sum[:, None]
        elif kind.startswith("gmm_"):
            cov_type = kind.split("_")[1]
            nm = cur["weights"].shape[1]
            nf = obs.shape[1]
            # Compute mixture responsibilities
            gamma_cm = np.zeros((len(obs), nc, nm))
            for c in range(nc):
                comp_lp = np.empty((len(obs), nm))
                for m in range(nm):
                    if cov_type == "full":
                        cov = cur["covars"][c][m]
                    elif cov_type == "diag":
                        cov = np.diag(cur["covars"][c][m])
                    elif cov_type == "spherical":
                        cov = cur["covars"][c][m] * np.eye(nf)
                    elif cov_type == "tied":
                        cov = cur["covars"][c]
                    else:
                        raise ValueError(cov_type)
                    comp_lp[:, m] = np.log(cur["weights"][c, m]) + stats.multivariate_normal.logpdf(
                        obs, mean=cur["means"][c, m], cov=cov
                    )
                comp_lp -= special.logsumexp(comp_lp, axis=1, keepdims=True)
                gamma_cm[:, c, :] = gamma_all[:, c : c + 1] * np.exp(comp_lp)
            pm_sum = gamma_cm.sum(axis=0)
            cur["weights"] = pm_sum / pm_sum.sum(axis=1, keepdims=True)
            new_m = np.einsum("tcm,tf->cmf", gamma_cm, obs) / pm_sum[:, :, None]
            cur["means"] = new_m
            if cov_type == "full":
                covs = np.empty((nc, nm, nf, nf))
                for c in range(nc):
                    for m in range(nm):
                        diff = obs - new_m[c, m]
                        covs[c, m] = (diff.T * gamma_cm[:, c, m]) @ diff / pm_sum[c, m]
                cur["covars"] = covs
            elif cov_type == "diag":
                covs = np.empty((nc, nm, nf))
                for c in range(nc):
                    for m in range(nm):
                        diff = obs - new_m[c, m]
                        covs[c, m] = (gamma_cm[:, c, m, None] * (diff ** 2)).sum(axis=0) / pm_sum[c, m]
                cur["covars"] = covs
            elif cov_type == "spherical":
                covs = np.empty((nc, nm))
                for c in range(nc):
                    for m in range(nm):
                        diff = obs - new_m[c, m]
                        covs[c, m] = (gamma_cm[:, c, m, None] * (diff ** 2)).sum() / (nf * pm_sum[c, m])
                cur["covars"] = covs
            elif cov_type == "tied":
                covs = np.empty((nc, nf, nf))
                for c in range(nc):
                    acc = np.zeros((nf, nf))
                    for m in range(nm):
                        diff = obs - new_m[c, m]
                        acc += (diff.T * gamma_cm[:, c, m]) @ diff
                    covs[c] = acc / post_sum[c]
                cur["covars"] = covs

    final_ll = 0.0
    for sub in seqs:
        lem = frame_loglik(sub, cur)
        ll, _, _, _, _, _ = py_forward_backward(cur["startprob"], cur["transmat"], lem)
        final_ll += ll

    return {
        "initial_log_prob": init_ll,
        "posteriors": init_post_all,
        "filtered": init_filt_all,
        "viterbi_log_prob": vit_ll,
        "viterbi_states": vit_states,
        "map_score": map_score,
        "map_states": map_states,
        "stationary": pi,
        "em5_lls": lls,
        "em5_final_ll": final_ll,
        "fitted": cur,
    }


# =============================================================================
# 3. Execute MoonBit `cmd/audit_suite` across JS, Wasm-GC, and Native
# =============================================================================
def resolve_native_binary(rel_base: str) -> str:
    for suffix in (".exe", ""):
        cand = ROOT / f"{rel_base}{suffix}"
        if cand.is_file():
            return str(cand)
    return str(ROOT / f"{rel_base}.exe")


def run_backend_audit_suite() -> Dict[str, Dict[str, Any]]:
    cmds = {
        "js": ["node", str(ROOT / "_build/js/release/build/cmd/audit_suite/audit_suite.js")],
        "wasm-gc": ["moonrun", str(ROOT / "_build/wasm-gc/release/build/cmd/audit_suite/audit_suite.wasm")],
        "native": [resolve_native_binary("_build/native/release/build/cmd/audit_suite/audit_suite")],
    }
    outputs = {}
    for target, cmd in cmds.items():
        proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", check=True)
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
        assert lines, f"No JSON output from audit_suite on {target}"
        data = json.loads(lines[-1])
        assert data["all_certified"] is True, f"audit_suite not all_certified on {target}"
        outputs[target] = data
    return outputs


def max_abs_diff(a: Any, b: Any) -> float:
    return float(np.max(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))


def check_3_backend_parity(outputs: Dict[str, Dict[str, Any]]) -> Dict[str, float]:
    keys = [
        "categorical",
        "gaussian_full",
        "gaussian_diag",
        "gaussian_spherical",
        "gaussian_tied",
        "poisson",
        "gmm_full",
        "gmm_diag",
        "gmm_spherical",
        "gmm_tied",
        "usgs_earthquakes",
        "old_faithful",
    ]
    base = outputs["js"]
    drifts: Dict[str, float] = {}
    for k in keys:
        max_d = 0.0
        for t in ("wasm-gc", "native"):
            cur = outputs[t][k]
            ref = base[k]
            assert cur["viterbi_states"] == ref["viterbi_states"], f"viterbi_states drift on {k}/{t}"
            max_d = max(max_d, abs(cur["initial_log_prob"] - ref["initial_log_prob"]))
            max_d = max(max_d, max_abs_diff(cur["posteriors"], ref["posteriors"]))
            max_d = max(max_d, max_abs_diff(cur["filtered"], ref["filtered"]))
            max_d = max(max_d, abs(cur["viterbi_log_prob"] - ref["viterbi_log_prob"]))
            max_d = max(max_d, max_abs_diff(cur["em5_history"]["log_likelihoods"], ref["em5_history"]["log_likelihoods"]))
            max_d = max(max_d, abs(cur["em5_history"]["final_log_prob"] - ref["em5_history"]["final_log_prob"]))
            max_d = max(max_d, max_abs_diff(cur["em5_model"]["transmat"], ref["em5_model"]["transmat"]))
        assert max_d < 1e-11, f"3-backend drift too large on {k}: {max_d}"
        drifts[k] = max_d
    return drifts


# =============================================================================
# 4. Canonical Benchmark Inputs (matching cmd/audit_suite/main.mbt)
# =============================================================================
def build_cases():
    cat_obs = np.array(
        [0, 0, 1, 0, 2, 2, 2, 1, 2, 0, 0, 0, 1, 2, 2, 1, 0, 0, 2, 2, 2, 2, 1, 0],
        dtype=np.int64,
    )
    g_obs = np.array(
        [
            [1.1, 0.4], [1.4, 0.9], [0.8, 0.2], [1.2, 0.7],
            [-1.5, -0.8], [-2.0, -1.2], [-1.7, -0.5], [-2.2, -1.4],
            [0.9, 0.5], [1.5, 1.0], [-1.8, -1.1], [-1.4, -0.9],
            [1.0, 0.3], [1.3, 0.6], [-1.9, -1.3], [-2.1, -1.0],
        ],
        dtype=np.float64,
    )
    p_obs = np.array(
        [
            [2, 1], [3, 0], [1, 2], [4, 1],
            [16, 25], [21, 30], [19, 24], [22, 28],
            [2, 1], [0, 2], [17, 27], [20, 23],
        ],
        dtype=np.int64,
    )
    g_start = [0.55, 0.45]
    g_trans = [[0.82, 0.18], [0.22, 0.78]]
    g_means = [[1.0, 0.5], [-1.8, -1.0]]

    return {
        "categorical": (
            {
                "startprob": [0.6, 0.4],
                "transmat": [[0.75, 0.25], [0.20, 0.80]],
                "emissionprob": [[0.60, 0.25, 0.15], [0.10, 0.30, 0.60]],
            },
            cat_obs,
            [14, 10],
            1 + 2 + 4,
        ),
        "gaussian_full": (
            {
                "startprob": g_start,
                "transmat": g_trans,
                "means": g_means,
                "covars": [[[0.50, 0.15], [0.15, 0.40]], [[0.60, -0.10], [-0.10, 0.45]]],
            },
            g_obs,
            [10, 6],
            1 + 2 + 4 + 6,
        ),
        "gaussian_diag": (
            {
                "startprob": g_start,
                "transmat": g_trans,
                "means": g_means,
                "covars": [[0.50, 0.40], [0.60, 0.45]],
            },
            g_obs,
            [10, 6],
            1 + 2 + 4 + 4,
        ),
        "gaussian_spherical": (
            {
                "startprob": g_start,
                "transmat": g_trans,
                "means": g_means,
                "covars": [0.45, 0.55],
            },
            g_obs,
            [10, 6],
            1 + 2 + 4 + 2,
        ),
        "gaussian_tied": (
            {
                "startprob": g_start,
                "transmat": g_trans,
                "means": g_means,
                "covars": [[0.55, 0.08], [0.08, 0.42]],
            },
            g_obs,
            [10, 6],
            1 + 2 + 4 + 3,
        ),
        "poisson": (
            {
                "startprob": [0.5, 0.5],
                "transmat": [[0.85, 0.15], [0.20, 0.80]],
                "lambdas": [[2.5, 1.2], [18.0, 26.0]],
            },
            p_obs,
            None,
            1 + 2 + 4,
        ),
        "gmm_full": (
            {
                "startprob": [0.55, 0.45],
                "transmat": [[0.85, 0.15], [0.18, 0.82]],
                "weights": [[0.6, 0.4], [0.35, 0.65]],
                "means": [[[0.8, 0.3], [1.6, 1.1]], [[-1.5, -0.7], [-2.3, -1.4]]],
                "covars": [
                    [[[0.45, 0.10], [0.10, 0.35]], [[0.40, -0.05], [-0.05, 0.38]]],
                    [[[0.50, 0.08], [0.08, 0.42]], [[0.48, -0.06], [-0.06, 0.45]]],
                ],
            },
            g_obs,
            [10, 6],
            None,
        ),
        "gmm_diag": (
            {
                "startprob": [0.55, 0.45],
                "transmat": [[0.85, 0.15], [0.18, 0.82]],
                "weights": [[0.6, 0.4], [0.35, 0.65]],
                "means": [[[0.8, 0.3], [1.6, 1.1]], [[-1.5, -0.7], [-2.3, -1.4]]],
                "covars": [
                    [[0.45, 0.35], [0.40, 0.38]],
                    [[0.50, 0.42], [0.48, 0.45]],
                ],
            },
            g_obs,
            [10, 6],
            None,
        ),
        "gmm_spherical": (
            {
                "startprob": [0.55, 0.45],
                "transmat": [[0.85, 0.15], [0.18, 0.82]],
                "weights": [[0.6, 0.4], [0.35, 0.65]],
                "means": [[[0.8, 0.3], [1.6, 1.1]], [[-1.5, -0.7], [-2.3, -1.4]]],
                "covars": [[0.42, 0.38], [0.48, 0.44]],
            },
            g_obs,
            [10, 6],
            None,
        ),
        "gmm_tied": (
            {
                "startprob": [0.55, 0.45],
                "transmat": [[0.85, 0.15], [0.18, 0.82]],
                "weights": [[0.6, 0.4], [0.35, 0.65]],
                "means": [[[0.8, 0.3], [1.6, 1.1]], [[-1.5, -0.7], [-2.3, -1.4]]],
                "covars": [[[0.46, 0.08], [0.08, 0.39]], [[0.52, -0.05], [-0.05, 0.44]]],
            },
            g_obs,
            [10, 6],
            None,
        ),
        "usgs_earthquakes": (
            {
                "startprob": [0.5, 0.3, 0.2],
                "transmat": [[0.85, 0.12, 0.03], [0.10, 0.80, 0.10], [0.05, 0.15, 0.80]],
                "lambdas": [[13.0], [20.0], [30.0]],
            },
            np.array(
                [
                    13, 14, 8, 10, 16, 26, 32, 27, 18, 32, 36, 24, 22, 23, 22, 18,
                    25, 21, 21, 14, 8, 11, 14, 23, 18, 17, 19, 20, 22, 19, 13, 26,
                    13, 14, 22, 24, 21, 22, 26, 21, 23, 24, 27, 41, 31, 27, 35, 26,
                    28, 36, 39, 21, 17, 22, 17, 19, 15, 34, 10, 15, 22, 18, 15, 20,
                    15, 22, 19, 16, 30, 27, 29, 23, 20, 16, 21, 21, 25, 16, 18, 15,
                    18, 14, 10, 15, 8, 15, 6, 11, 8, 7, 18, 16, 13, 12, 13, 20,
                    15, 16, 12, 18, 15, 16, 13, 15, 16, 11, 11,
                ],
                dtype=np.int64,
            ).reshape(-1, 1),
            None,
            2 + 6 + 3,
        ),
        "old_faithful": (
            {
                "startprob": [0.5, 0.5],
                "transmat": [[0.4, 0.6], [0.5, 0.5]],
                "means": [[2.0, 54.0], [4.3, 80.0]],
                "covars": [[[0.15, 0.8], [0.8, 35.0]], [[0.20, 0.9], [0.9, 36.0]]],
            },
            np.array(
                json.loads((ROOT / "examples" / "old_faithful_gaussian_full.json").read_text(encoding="utf-8"))["observations"],
                dtype=np.float64,
            ),
            None,
            1 + 2 + 4 + 6,
        ),
    }


# =============================================================================
# 5. Optional Head-to-Head Verification Against Real Upstream `hmmlearn`
# =============================================================================
def verify_against_upstream_hmmlearn(mb_data: Dict[str, Any], cases: Dict[str, Any]) -> None:
    try:
        import hmmlearn
        from hmmlearn import hmm as hl
    except ImportError:
        print("INFO Upstream `hmmlearn` not installed locally; skipping optional upstream differential check (enabled in CI).")
        return

    print(f"\n=== Upstream hmmlearn {hmmlearn.__version__} Head-to-Head Cross-Verification ===")
    max_up_ll = 0.0
    max_up_em = 0.0

    # 1. CategoricalHMM
    p, obs, lengths, _ = cases["categorical"]
    m = hl.CategoricalHMM(n_components=2, n_features=3, init_params="", params="ste", n_iter=5, tol=0.0)
    m.startprob_ = np.array(p["startprob"])
    m.transmat_ = np.array(p["transmat"])
    m.emissionprob_ = np.array(p["emissionprob"])
    x_cat = obs.reshape(-1, 1)
    ll, post = m.score_samples(x_cat, lengths)
    vll, vst = m.decode(x_cat, lengths, algorithm="viterbi")
    mll, mst = m.decode(x_cat, lengths, algorithm="map")
    mb = mb_data["categorical"]
    d_ll = abs(ll - mb["initial_log_prob"])
    d_post = max_abs_diff(post, mb["posteriors"])
    d_aic = abs(m.aic(x_cat, lengths) - mb["aic"])
    d_bic = abs(m.bic(x_cat, lengths) - mb["bic"])
    assert vst.tolist() == mb["viterbi_states"]
    assert mst.tolist() == mb["map_states"]
    assert abs(mll - mb["map_score"]) < 1e-11
    m.fit(x_cat, lengths)
    d_em = abs(m.score(x_cat, lengths) - mb["em5_history"]["final_log_prob"])
    assert max(d_ll, d_post, d_aic, d_bic, d_em) < 1e-10
    max_up_ll = max(max_up_ll, d_ll)
    max_up_em = max(max_up_em, d_em)
    print(f"  PASS hmmlearn CategoricalHMM    | dLL={d_ll:.3e} dPost={d_post:.3e} dEM5_LL={d_em:.3e} dAIC={d_aic:.3e}")

    # 2. GaussianHMM (all 4 covariance types, MLE priors=0)
    for ct in ("full", "diag", "spherical", "tied"):
        key = f"gaussian_{ct}"
        p, obs, lengths, _ = cases[key]
        m = hl.GaussianHMM(
            n_components=2,
            covariance_type=ct,
            min_covar=1e-6,
            covars_prior=0.0,
            covars_weight=0.0,
            init_params="",
            params="stmc",
            n_iter=5,
            tol=0.0,
        )
        m.startprob_ = np.array(p["startprob"])
        m.transmat_ = np.array(p["transmat"])
        m.means_ = np.array(p["means"])
        m.covars_ = np.array(p["covars"])
        ll, post = m.score_samples(obs, lengths)
        vll, vst = m.decode(obs, lengths, algorithm="viterbi")
        mb = mb_data[key]
        d_ll = abs(ll - mb["initial_log_prob"])
        d_post = max_abs_diff(post, mb["posteriors"])
        d_aic = abs(m.aic(obs, lengths) - mb["aic"])
        d_bic = abs(m.bic(obs, lengths) - mb["bic"])
        assert vst.tolist() == mb["viterbi_states"]
        m.fit(obs, lengths)
        d_em = abs(m.score(obs, lengths) - mb["em5_history"]["final_log_prob"])
        assert max(d_ll, d_post, d_aic, d_bic, d_em) < 1e-10, (key, d_ll, d_post, d_em)
        max_up_ll = max(max_up_ll, d_ll)
        max_up_em = max(max_up_em, d_em)
        print(f"  PASS hmmlearn GaussianHMM({ct:9s}) | dLL={d_ll:.3e} dPost={d_post:.3e} dEM5_LL={d_em:.3e} dAIC={d_aic:.3e}")

    # 3. PoissonHMM
    p, obs, lengths, _ = cases["poisson"]
    m = hl.PoissonHMM(n_components=2, init_params="", params="stl", n_iter=5, tol=0.0)
    m.startprob_ = np.array(p["startprob"])
    m.transmat_ = np.array(p["transmat"])
    m.lambdas_ = np.array(p["lambdas"])
    ll, post = m.score_samples(obs)
    vll, vst = m.decode(obs, algorithm="viterbi")
    mb = mb_data["poisson"]
    d_ll = abs(ll - mb["initial_log_prob"])
    d_post = max_abs_diff(post, mb["posteriors"])
    d_aic = abs(m.aic(obs) - mb["aic"])
    d_bic = abs(m.bic(obs) - mb["bic"])
    assert vst.tolist() == mb["viterbi_states"]
    m.fit(obs)
    d_em = abs(m.score(obs) - mb["em5_history"]["final_log_prob"])
    assert max(d_ll, d_post, d_aic, d_bic, d_em) < 1e-10
    max_up_ll = max(max_up_ll, d_ll)
    max_up_em = max(max_up_em, d_em)
    print(f"  PASS hmmlearn PoissonHMM        | dLL={d_ll:.3e} dPost={d_post:.3e} dEM5_LL={d_em:.3e} dAIC={d_aic:.3e}")

    # 4. GMMHMM (ALL 4 covariance types: Full, Diag, Spherical, Tied inference + Viterbi exact parity)
    for ct in ("full", "diag", "spherical", "tied"):
        key = f"gmm_{ct}"
        p, obs, lengths, _ = cases[key]
        m = hl.GMMHMM(n_components=2, n_mix=2, covariance_type=ct, init_params="")
        m.startprob_ = np.array(p["startprob"])
        m.transmat_ = np.array(p["transmat"])
        m.weights_ = np.array(p["weights"])
        m.means_ = np.array(p["means"])
        m.covars_ = np.array(p["covars"])
        ll, post = m.score_samples(obs, lengths)
        vll, vst = m.decode(obs, lengths, algorithm="viterbi")
        mb = mb_data[key]
        d_ll = abs(ll - mb["initial_log_prob"])
        d_post = max_abs_diff(post, mb["posteriors"])
        d_vll = abs(vll - mb["viterbi_log_prob"])
        assert vst.tolist() == mb["viterbi_states"]
        assert max(d_ll, d_post, d_vll) < 1e-10
        max_up_ll = max(max_up_ll, d_ll)
        print(f"  PASS hmmlearn GMMHMM({ct:9s}) | dLL={d_ll:.3e} dPost={d_post:.3e} dVitLL={d_vll:.3e}")

    # 5. Real-world USGS 1900-2006 Earthquakes PoissonHMM (10-step EM + AIC/BIC + Viterbi)
    p, obs, _, _ = cases["usgs_earthquakes"]
    m = hl.PoissonHMM(n_components=3, init_params="", params="stl", n_iter=10, tol=0.0)
    m.startprob_ = np.array(p["startprob"])
    m.transmat_ = np.array(p["transmat"])
    m.lambdas_ = np.array(p["lambdas"])
    ll, post = m.score_samples(obs)
    vll, vst = m.decode(obs, algorithm="viterbi")
    mb = mb_data["usgs_earthquakes"]
    d_ll = abs(ll - mb["initial_log_prob"])
    d_post = max_abs_diff(post, mb["posteriors"])
    d_aic = abs(m.aic(obs) - mb["aic"])
    d_bic = abs(m.bic(obs) - mb["bic"])
    assert vst.tolist() == mb["viterbi_states"]
    m.fit(obs)
    d_em = abs(m.score(obs) - mb["em5_history"]["final_log_prob"])
    assert max(d_ll, d_post, d_aic, d_bic, d_em) < 1e-10
    max_up_ll = max(max_up_ll, d_ll)
    max_up_em = max(max_up_em, d_em)
    print(f"  PASS hmmlearn USGS Earthquakes  | dLL={d_ll:.3e} dPost={d_post:.3e} dEM10_LL={d_em:.3e} dAIC={d_aic:.3e}")

    # 6. Real-world Yellowstone Old Faithful Geyser 1985 GaussianHMM Full (10-step EM + AIC/BIC + Viterbi)
    p, obs, _, _ = cases["old_faithful"]
    m = hl.GaussianHMM(
        n_components=2,
        covariance_type="full",
        min_covar=1e-3,
        covars_prior=0.0,
        covars_weight=0.0,
        init_params="",
        params="stmc",
        n_iter=10,
        tol=0.0,
    )
    m.startprob_ = np.array(p["startprob"])
    m.transmat_ = np.array(p["transmat"])
    m.means_ = np.array(p["means"])
    m.covars_ = np.array(p["covars"])
    ll, post = m.score_samples(obs)
    vll, vst = m.decode(obs, algorithm="viterbi")
    mb = mb_data["old_faithful"]
    d_ll = abs(ll - mb["initial_log_prob"])
    d_post = max_abs_diff(post, mb["posteriors"])
    d_aic = abs(m.aic(obs) - mb["aic"])
    d_bic = abs(m.bic(obs) - mb["bic"])
    assert vst.tolist() == mb["viterbi_states"]
    m.fit(obs)
    d_em = abs(m.score(obs) - mb["em5_history"]["final_log_prob"])
    assert max(d_ll, d_post, d_aic, d_bic, d_em) < 1e-9, (d_ll, d_post, d_em)
    max_up_ll = max(max_up_ll, d_ll)
    max_up_em = max(max_up_em, d_em)
    print(f"  PASS hmmlearn Old Faithful      | dLL={d_ll:.3e} dPost={d_post:.3e} dEM10_LL={d_em:.3e} dAIC={d_aic:.3e}")

    print(f"PASS Upstream hmmlearn differential suite passed (max dLL={max_up_ll:.3e}, max dEM_LL={max_up_em:.3e})")


# =============================================================================
# Main
# =============================================================================
def main() -> int:
    verify_license_and_notice()
    outputs = run_backend_audit_suite()
    drifts = check_3_backend_parity(outputs)
    mb_ref = outputs["wasm-gc"]
    cases = build_cases()

    print("\n=== Independent Python + NumPy + SciPy Clean-Room Oracle & 3-Backend Parity ===")
    print(f"{'Model Config':20s} | {'dLL':>10s} | {'dPost':>10s} | {'dEM5_LL':>10s} | {'dParam':>10s} | {'3-Backend':>10s}")
    print("-" * 86)

    global_max_err = 0.0
    global_max_drift = max(drifts.values())

    for key, (params, obs, lengths, n_free) in cases.items():
        n_em = 10 if key in ("usgs_earthquakes", "old_faithful") else 5
        py_res = py_eval_and_em(key, params, obs, lengths, n_iter=n_em)
        mb = mb_ref[key]

        d_ll = abs(py_res["initial_log_prob"] - mb["initial_log_prob"])
        d_post = max_abs_diff(py_res["posteriors"], mb["posteriors"])
        d_filt = max_abs_diff(py_res["filtered"], mb["filtered"])
        d_vll = abs(py_res["viterbi_log_prob"] - mb["viterbi_log_prob"])
        assert py_res["viterbi_states"] == mb["viterbi_states"], f"Viterbi state mismatch on {key}"
        assert d_filt < 1e-11, f"Causal filter mismatch on {key}: {d_filt}"
        assert max_abs_diff(mb["filtered"][-1], mb["posteriors"][-1]) < 1e-12, (
            f"Final-frame filter != posterior on {key}"
        )

        if key == "categorical":
            assert py_res["map_states"] == mb["map_states"]
            assert abs(py_res["map_score"] - mb["map_score"]) < 1e-11
            assert max_abs_diff(py_res["stationary"], mb["stationary"]) < 1e-11

        if n_free is not None:
            py_aic = -2.0 * py_res["initial_log_prob"] + 2.0 * n_free
            py_bic = -2.0 * py_res["initial_log_prob"] + n_free * math.log(len(obs))
            assert abs(py_aic - mb["aic"]) < 1e-10, f"AIC mismatch on {key}"
            assert abs(py_bic - mb["bic"]) < 1e-10, f"BIC mismatch on {key}"

        mb_lls = mb["em5_history"]["log_likelihoods"]
        k_steps = len(mb_lls)
        assert 1 <= k_steps <= n_em
        if k_steps < n_em:
            assert mb["em5_history"]["converged"] is True, f"Stopped early without converged=True on {key}"
            assert abs(py_res["em5_lls"][k_steps - 1] - py_res["em5_final_ll"]) < 1e-10
        d_em_trace = max_abs_diff(py_res["em5_lls"][:k_steps], mb_lls)
        d_em_final = abs(py_res["em5_final_ll"] - mb["em5_history"]["final_log_prob"])
        d_em = max(d_em_trace, d_em_final)

        d_param = max(
            max_abs_diff(py_res["fitted"]["startprob"], mb["em5_model"]["startprob"]),
            max_abs_diff(py_res["fitted"]["transmat"], mb["em5_model"]["transmat"]),
        )
        if key == "categorical":
            d_param = max(d_param, max_abs_diff(py_res["fitted"]["emissionprob"], mb["em5_model"]["emissionprob"]))
        elif key.startswith("gaussian_") or key == "old_faithful":
            d_param = max(
                d_param,
                max_abs_diff(py_res["fitted"]["means"], mb["em5_model"]["means"]),
                max_abs_diff(py_res["fitted"]["covars"], mb["em5_model"]["covars"]),
            )
        elif key in ("poisson", "usgs_earthquakes"):
            d_param = max(d_param, max_abs_diff(py_res["fitted"]["lambdas"], mb["em5_model"]["lambdas"]))
        elif key.startswith("gmm_"):
            d_param = max(
                d_param,
                max_abs_diff(py_res["fitted"]["weights"], mb["em5_model"]["weights"]),
                max_abs_diff(py_res["fitted"]["means"], mb["em5_model"]["means"]),
                max_abs_diff(py_res["fitted"]["covars"], mb["em5_model"]["covars"]),
            )

        assert max(d_ll, d_post, d_filt, d_vll, d_em, d_param) < 1e-10, (
            f"Oracle tolerance exceeded on {key}: dLL={d_ll}, dPost={d_post}, dFilt={d_filt}, dVLL={d_vll}, dEM={d_em}, dParam={d_param}"
        )
        global_max_err = max(global_max_err, d_ll, d_post, d_filt, d_vll, d_em, d_param)
        print(f"{key:20s} | {d_ll:10.3e} | {max(d_post, d_filt):10.3e} | {d_em:10.3e} | {d_param:10.3e} | {drifts[key]:10.3e}")

    print(
        f"\nPASS All {len(cases)} model configurations verified against independent NumPy/SciPy oracle "
        f"(global max error={global_max_err:.3e}, max 3-backend drift={global_max_drift:.3e})"
    )

    verify_against_upstream_hmmlearn(mb_ref, cases)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

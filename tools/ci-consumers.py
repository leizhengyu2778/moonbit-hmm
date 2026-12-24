#!/usr/bin/env python3
"""Production CLI contract & boundary test suite for tools/hmm.cjs (25 real subprocess checks)."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "tools" / "hmm.cjs"
EX = ROOT / "examples"


def run_cli(args, cwd: Path = ROOT, stdin_bytes: bytes | None = None):
    proc = subprocess.run(
        ["node", str(CLI), *args],
        cwd=str(cwd),
        input=stdin_bytes,
        capture_output=True,
    )
    return (
        proc.returncode,
        proc.stdout.decode("utf-8", errors="replace"),
        proc.stderr.decode("utf-8", errors="replace"),
    )


def main() -> int:
    checks = 0

    # 1. --help exits 0
    rc, out, _ = run_cli(["--help"])
    assert rc == 0 and "moonbit.hmm.v1" in out and "--stdin" in out and "--exclusive" in out
    checks += 1

    # 2-7. validate all 6 example workloads -> exit 0 + schema
    for fname in (
        "casino_categorical.json",
        "weather_categorical.json",
        "regime_gaussian_full.json",
        "regime_gaussian_diag.json",
        "counts_poisson.json",
        "bimodal_gmm.json",
    ):
        rc, out, _ = run_cli(["validate", str(EX / fname)])
        assert rc == 0, f"validate failed on {fname}: {out}"
        v = json.loads(out)
        assert v["ok"] is True and v["schema"] == "moonbit.hmm.v1"
        checks += 1

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)

        # 8. validate malformed JSON -> exit 2 + ok:false + schema
        bad_json = tdp / "bad.json"
        bad_json.write_text('{"model": {"model_type": "categorical", "startprob": [0.7, 0.7]}}', encoding="utf-8")
        rc, out, _ = run_cli(["validate", str(bad_json)])
        assert rc == 2
        v_bad = json.loads(out)
        assert v_bad["ok"] is False and v_bad["schema"] == "moonbit.hmm.v1"
        checks += 1

        # 9. score via --stdin - with UTF-8 BOM
        raw_casino = (EX / "casino_categorical.json").read_bytes()
        rc, out, _ = run_cli(["score", "--stdin", "-"], stdin_bytes=b"\xef\xbb\xbf" + raw_casino)
        assert rc == 0
        sc = json.loads(out)
        assert sc["ok"] is True and sc["schema"] == "moonbit.hmm.v1"
        assert len(sc["posteriors"]) == 60 and abs(sum(sc["stationary_distribution"]) - 1.0) < 1e-12
        checks += 1

        # 10. score via --stdin without '-'
        rc, out, _ = run_cli(["score", "--stdin"], stdin_bytes=raw_casino)
        assert rc == 0 and json.loads(out)["ok"] is True
        checks += 1

        # 11. empty stdin rejected with exit 2
        rc, _, err = run_cli(["score", "--stdin", "-"], stdin_bytes=b"")
        assert rc == 2 and "Empty stdin" in err
        checks += 1

        # 12. invalid UTF-8 on stdin rejected with exit 2
        rc, _, err = run_cli(["score", "--stdin", "-"], stdin_bytes=b'{"bad": \xff\xfe}')
        assert rc == 2 and "Invalid UTF-8" in err
        checks += 1

        # 13. decode Viterbi and MAP override
        rc, out_v, _ = run_cli(["decode", "--algorithm", "viterbi", str(EX / "weather_categorical.json")])
        assert rc == 0 and json.loads(out_v)["decode"]["algorithm"] == "Viterbi"
        checks += 1
        rc, out_m, _ = run_cli(["decode", "--algorithm", "map", str(EX / "weather_categorical.json")])
        assert rc == 0 and json.loads(out_m)["decode"]["algorithm"] == "Map"
        checks += 1

        # 14-17. fit across all 4 model families -> exit 0 + audit.certified == True
        for fname in (
            "casino_categorical.json",
            "regime_gaussian_full.json",
            "counts_poisson.json",
            "bimodal_gmm.json",
        ):
            rc, out, _ = run_cli(["fit", str(EX / fname)])
            assert rc == 0, f"fit failed on {fname}: {out}"
            res = json.loads(out)
            assert res["ok"] is True and res["schema"] == "moonbit.hmm.v1"
            assert res["audit"]["certified"] is True and res["history"]["monotone"] is True
            checks += 1

        # 18. --out + --exclusive atomic publish succeeds once, refuses overwrite on second run
        out_fit = tdp / "fitted.json"
        rc, out, _ = run_cli(["fit", "--out", str(out_fit), "--exclusive", str(EX / "regime_gaussian_diag.json")])
        assert rc == 0 and out_fit.is_file()
        assert json.loads(out_fit.read_text(encoding="utf-8")) == json.loads(out)
        checks += 1
        rc2, _, err2 = run_cli(["fit", "--out", str(out_fit), "--exclusive", str(EX / "regime_gaussian_diag.json")])
        assert rc2 == 2 and "exclusive publish" in err2
        checks += 1

        # 19. sample deterministic with explicit seed & via --stdin
        rc, out_s1, _ = run_cli(["sample", str(EX / "counts_poisson.json"), "25", "77"])
        rc2, out_s2, _ = run_cli(["sample", "--stdin", "25", "77"], stdin_bytes=(EX / "counts_poisson.json").read_bytes())
        assert rc == 0 and rc2 == 0 and out_s1 == out_s2
        s_obj = json.loads(out_s1)
        assert len(s_obj["observations"]) == 25 and len(s_obj["states"]) == 25
        checks += 1

        # 20. audit exit 3 on uncertified impossible zero-probability observation sequence
        imp = tdp / "impossible.json"
        imp.write_text(
            json.dumps({
                "model": {
                    "model_type": "categorical",
                    "startprob": [1.0, 0.0],
                    "transmat": [[1.0, 0.0], [0.0, 1.0]],
                    "emissionprob": [[1.0, 0.0], [0.0, 1.0]],
                },
                "observations": [0, 1],
            }),
            encoding="utf-8",
        )
        rc, out_imp, _ = run_cli(["audit", str(imp)])
        assert rc == 3 and json.loads(out_imp)["audit"]["certified"] is False
        checks += 1

        # 21. svg with --fit and --exclusive publish
        svg_file = tdp / "regimes.svg"
        rc, _, _ = run_cli(["svg", "--fit", "--exclusive", str(EX / "regime_gaussian_full.json"), str(svg_file)])
        assert rc == 0
        svg_text = svg_file.read_text(encoding="utf-8")
        assert svg_text.startswith("<svg ") and "EM Log-Likelihood Convergence" in svg_text and "AUDIT CERTIFIED" in svg_text
        checks += 1

        # 22. Unicode / CJK directory with spaces & cross-CWD invocation
        uni_dir = tdp / "马尔可夫 测试"
        uni_dir.mkdir()
        uni_wl = uni_dir / "高斯 模型.json"
        uni_wl.write_bytes((EX / "regime_gaussian_full.json").read_bytes())
        rc, out_u, _ = run_cli(["audit", "高斯 模型.json"], cwd=uni_dir)
        assert rc == 0 and json.loads(out_u)["audit"]["certified"] is True
        checks += 1

        # 23-25. Unknown command, missing file, bad sample count -> exit 2
        rc, _, _ = run_cli(["unknown_cmd", str(EX / "casino_categorical.json")])
        assert rc == 2
        checks += 1
        rc, _, _ = run_cli(["score", str(tdp / "missing.json")])
        assert rc == 2
        checks += 1
        rc, _, _ = run_cli(["sample", str(EX / "casino_categorical.json"), "0"])
        assert rc == 2
        checks += 1

    print(f"PASS All {checks} CLI consumer contract & boundary checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

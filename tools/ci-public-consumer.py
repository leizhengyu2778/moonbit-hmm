#!/usr/bin/env python3
"""Build and run the standalone external public-package consumer (`examples/public_consumer`)
inside an isolated `moon work` workspace across JS, Wasm-GC, and Native backends."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP = {"_build", ".git", ".mooncakes", "__pycache__", "node_modules"}


def copy_tree(src: Path, dst: Path) -> None:
    def ignore(directory, names):
        return [n for n in names if n in SKIP]

    shutil.copytree(src, dst, ignore=ignore)


def run_cmd(cmd, cwd: Path, env: dict) -> str:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command {cmd} failed ({proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc.stdout


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="hmm-pub-consumer-") as td:
        ws = Path(td)
        product = ws / "product"
        receiver = ws / "receiver"
        copy_tree(ROOT, product)
        shutil.copytree(ROOT / "examples" / "public_consumer", receiver)
        nested = product / "examples" / "public_consumer"
        if nested.exists():
            shutil.rmtree(nested)

        env = os.environ.copy()
        run_cmd(["moon", "work", "init", "./product", "./receiver"], ws, env)
        env["MOON_WORK"] = str((ws / "moon.work").resolve())

        results = {}
        for target in ("js", "wasm-gc", "native"):
            run_cmd(["moon", "-C", str(receiver), "check", "--target", target, "--deny-warn"], ws, env)
            out = run_cmd(["moon", "-C", str(receiver), "run", ".", "--target", target], ws, env)
            lines = [ln.strip() for ln in out.splitlines() if ln.strip().startswith("{")]
            assert lines, f"No JSON output from public_consumer on {target}:\n{out}"
            payload = json.loads(lines[-1])
            assert payload["ok"] is True, f"public_consumer ok=False on {target}: {payload}"
            assert payload["categorical_certified"] is True
            assert payload["gaussian_certified"] is True
            assert payload["poisson_certified"] is True
            assert payload["gmm_certified"] is True
            assert payload["categorical_viterbi_len"] == 80
            assert payload["categorical_map_len"] == 80
            assert payload["svg_bytes"] > 1000
            results[target] = payload
            print(
                f"  PASS public_consumer [{target:7s}] | cat_ll={payload['categorical_ll']:.4f} "
                f"gau_ll={payload['gaussian_ll']:.4f} poi_ll={payload['poisson_ll']:.4f} "
                f"gmm_ll={payload['gmm_ll']:.4f} svg={payload['svg_bytes']}B"
            )

        base = results["js"]
        for t in ("wasm-gc", "native"):
            cur = results[t]
            for k in ("categorical_ll", "gaussian_ll", "poisson_ll", "gmm_ll"):
                drift = abs(cur[k] - base[k])
                assert drift < 1e-10, f"Cross-backend mismatch on {k}: js={base[k]} vs {t}={cur[k]} (drift={drift})"
            assert cur["svg_bytes"] == base["svg_bytes"]

    print("PASS Standalone public-package consumer verified on JS, Wasm-GC, and Native!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

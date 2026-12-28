#!/usr/bin/env python3
"""Measure end-to-end release execution latency across JS, Wasm-GC, and Native backends."""

from __future__ import annotations

import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def bench(cmd: list[str], runs: int = 5) -> float:
    # Warm-up
    subprocess.run(cmd, cwd=str(ROOT), check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    samples = []
    for _ in range(runs):
        t0 = time.perf_counter()
        subprocess.run(cmd, cwd=str(ROOT), check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        samples.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(samples)


def main() -> int:
    exe_ext = ".exe" if os.name == "nt" else ""
    workloads = {
        "cmd/main (5 workloads EM + decode + USGS + audit)": {
            "js": ["node", str(ROOT / "_build/js/release/build/cmd/main/main.js")],
            "wasm-gc": ["moonrun", str(ROOT / "_build/wasm-gc/release/build/cmd/main/main.wasm")],
            "native": [str(ROOT / f"_build/native/release/build/cmd/main/main{exe_ext}")],
        },
        "cmd/audit_suite (11 configs incl. GMM-4 & USGS)": {
            "js": ["node", str(ROOT / "_build/js/release/build/cmd/audit_suite/audit_suite.js")],
            "wasm-gc": ["moonrun", str(ROOT / "_build/wasm-gc/release/build/cmd/audit_suite/audit_suite.wasm")],
            "native": [str(ROOT / f"_build/native/release/build/cmd/audit_suite/audit_suite{exe_ext}")],
        },
        "cmd/render_svg (3-regime Full Gaussian EM + SVG)": {
            "js": ["node", str(ROOT / "_build/js/release/build/cmd/render_svg/render_svg.js")],
            "wasm-gc": ["moonrun", str(ROOT / "_build/wasm-gc/release/build/cmd/render_svg/render_svg.wasm")],
            "native": [str(ROOT / f"_build/native/release/build/cmd/render_svg/render_svg{exe_ext}")],
        },
    }
    print(f"{'Workload':55s} | {'JS (ms)':>10s} | {'Wasm-GC (ms)':>12s} | {'Native (ms)':>11s}")
    print("-" * 98)
    for name, cmds in workloads.items():
        js_ms = bench(cmds["js"])
        wasm_ms = bench(cmds["wasm-gc"])
        nat_ms = bench(cmds["native"])
        print(f"{name:55s} | {js_ms:10.2f} | {wasm_ms:12.2f} | {nat_ms:11.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

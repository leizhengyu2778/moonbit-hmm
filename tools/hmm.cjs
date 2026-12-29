#!/usr/bin/env node
"use strict";

const crypto = require("node:crypto");
const fs = require("node:fs");
const path = require("node:path");
const { TextDecoder } = require("node:util");

const HELP_TEXT = `moonbit-hmm CLI (Pure MoonBit 1.0 Hidden Markov Model Engine — hmmlearn Port)

Usage:
  node tools/hmm.cjs --help
  node tools/hmm.cjs validate [--stdin] [--out <file> [--exclusive]] <workload.json | ->
  node tools/hmm.cjs score    [--stdin] [--out <file> [--exclusive]] <workload.json | ->
  node tools/hmm.cjs filter   [--stdin] [--out <file> [--exclusive]] <workload.json | ->
  node tools/hmm.cjs decode   [--stdin] [--algorithm viterbi|map] [--out <file> [--exclusive]] <workload.json | ->
  node tools/hmm.cjs fit      [--stdin] [--out <file> [--exclusive]] <workload.json | ->
  node tools/hmm.cjs select   [--min-states <k>] [--max-states <k>] [--criterion aic|bic] [--restarts <r>] [--stdin] [--out <file> [--exclusive]] <workload.json | ->
  node tools/hmm.cjs sample   [--stdin] [--out <file> [--exclusive]] <workload.json | -> <n_samples> [seed]
  node tools/hmm.cjs audit    [--stdin] [--out <file> [--exclusive]] <workload.json | ->
  node tools/hmm.cjs svg      [--stdin] [--fit] [--out <file>] [--exclusive] <workload.json | -> [output.svg]

Options:
  --stdin                 Read HMM JSON workload from stdin (with '-' or omitted path)
  --algorithm <alg>       Override decoder algorithm for decode: viterbi | map
  --min-states <k>        Minimum hidden state count for select (default: 1)
  --max-states <k>        Maximum hidden state count for select (default: 4)
  --criterion <aic|bic>   Model selection criterion for select (default: bic)
  --restarts <r>          Deterministic EM restarts per candidate for select (default: 4)
  --fit                   Run Baum-Welch EM before rendering SVG (adds EM curve panel)
  --out <file>            Save JSON or SVG output to <file>
  --exclusive             Atomically publish output via temp file + hard link; fail if target exists

JSON Schema:
  All JSON responses include "schema": "moonbit.hmm.v1".

Input Encoding:
  Strict UTF-8 (single optional leading UTF-8 BOM accepted; invalid UTF-8 exits 2).

Exit codes:
  0  Valid / scored / decoded / sampled / fitted & audit-certified / SVG written
  2  Usage, file I/O, UTF-8 decoding, exclusive publish collision, or JSON/model validation error
  3  Audit certificate failed (conservation, SPD, EM monotonicity, or non-finite log-likelihood)
`;

function loadCore() {
  const root = path.resolve(__dirname, "..");
  const candidates = [
    path.join(root, "_build", "js", "release", "build", "js", "js.js"),
    path.join(root, "_build", "js", "debug", "build", "js", "js.js"),
  ];
  for (const p of candidates) {
    if (fs.existsSync(p)) {
      return require(p);
    }
  }
  console.error(
    "Compiled MoonBit JS bundle not found. Run: moon build --target js --release"
  );
  process.exit(2);
}

function decodeUtf8Strict(raw, label) {
  try {
    return new TextDecoder("utf-8", { fatal: true }).decode(raw);
  } catch (err) {
    console.error(`Invalid UTF-8 in ${label}: ${err.message}`);
    process.exit(2);
  }
}

function readInputText(argPath, allowStdin) {
  if (allowStdin && argPath === "-") {
    let raw;
    try {
      raw = fs.readFileSync(0);
    } catch (err) {
      console.error(`Failed to read stdin: ${err.message}`);
      process.exit(2);
    }
    if (raw.length === 0) {
      console.error("Empty stdin input for HMM JSON workload");
      process.exit(2);
    }
    return decodeUtf8Strict(raw, "stdin");
  }
  let raw;
  try {
    raw = fs.readFileSync(argPath);
  } catch (err) {
    console.error(`Failed to read file '${argPath}': ${err.message}`);
    process.exit(2);
  }
  return decodeUtf8Strict(raw, `'${argPath}'`);
}

function writeFileOutput(destPath, content, exclusive) {
  const resolved = path.resolve(destPath);
  const parent = path.dirname(resolved);
  if (!exclusive) {
    try {
      fs.writeFileSync(resolved, content, "utf8");
      return;
    } catch (err) {
      console.error(`Failed to write '${destPath}': ${err.message}`);
      process.exit(2);
    }
  }
  const tmpName = `.hmm-tmp-${process.pid}-${crypto.randomBytes(6).toString("hex")}`;
  const tmpPath = path.join(parent, tmpName);
  let fd = null;
  let linked = false;
  try {
    fd = fs.openSync(tmpPath, "wx", 0o644);
    fs.writeFileSync(fd, content, "utf8");
    fs.fsyncSync(fd);
    fs.closeSync(fd);
    fd = null;
    fs.linkSync(tmpPath, resolved);
    linked = true;
  } catch (err) {
    if (fd !== null) {
      try {
        fs.closeSync(fd);
      } catch (_) {}
    }
    try {
      if (fs.existsSync(tmpPath)) {
        fs.unlinkSync(tmpPath);
      }
    } catch (_) {}
    console.error(`Failed exclusive publish to '${destPath}': ${err.message}`);
    process.exit(2);
  }
  try {
    fs.unlinkSync(tmpPath);
  } catch (err) {
    console.error(
      `Published '${destPath}' but failed cleaning temp '${tmpPath}': ${err.message}`
    );
    process.exit(2);
  }
  if (!linked) {
    process.exit(2);
  }
}

function writeStdoutAndExit(text, exitCode) {
  process.stdout.on("error", (err) => {
    console.error(`stdout: ${err.message}`);
    process.exit(2);
  });
  process.stdout.write(text, () => {
    process.exit(exitCode);
  });
}

function parseFlags(args) {
  let allowStdin = false;
  let exclusive = false;
  let runFit = false;
  let outPath = null;
  let algorithm = "";
  let minStates = 1;
  let maxStates = 4;
  let criterion = "bic";
  let restarts = 4;
  const positional = [];
  for (let i = 0; i < args.length; i++) {
    const tok = args[i];
    if (tok === "--stdin") {
      allowStdin = true;
    } else if (tok === "--exclusive") {
      exclusive = true;
    } else if (tok === "--fit") {
      runFit = true;
    } else if (tok === "--out") {
      if (i + 1 >= args.length) {
        console.error("--out requires a destination file path");
        process.exit(2);
      }
      outPath = args[++i];
    } else if (tok === "--algorithm") {
      if (i + 1 >= args.length) {
        console.error("--algorithm requires 'viterbi' or 'map'");
        process.exit(2);
      }
      algorithm = args[++i];
    } else if (tok === "--min-states") {
      if (i + 1 >= args.length) {
        console.error("--min-states requires a positive integer");
        process.exit(2);
      }
      minStates = Number(args[++i]);
      if (!Number.isInteger(minStates) || minStates <= 0) {
        console.error("--min-states must be a positive integer");
        process.exit(2);
      }
    } else if (tok === "--max-states") {
      if (i + 1 >= args.length) {
        console.error("--max-states requires a positive integer");
        process.exit(2);
      }
      maxStates = Number(args[++i]);
      if (!Number.isInteger(maxStates) || maxStates <= 0) {
        console.error("--max-states must be a positive integer");
        process.exit(2);
      }
    } else if (tok === "--criterion") {
      if (i + 1 >= args.length) {
        console.error("--criterion requires 'aic' or 'bic'");
        process.exit(2);
      }
      criterion = args[++i];
    } else if (tok === "--restarts") {
      if (i + 1 >= args.length) {
        console.error("--restarts requires a positive integer");
        process.exit(2);
      }
      restarts = Number(args[++i]);
      if (!Number.isInteger(restarts) || restarts <= 0) {
        console.error("--restarts must be a positive integer");
        process.exit(2);
      }
    } else if (tok.startsWith("--")) {
      console.error(`Unknown option '${tok}'. Use --help.`);
      process.exit(2);
    } else {
      positional.push(tok);
    }
  }
  return {
    allowStdin,
    exclusive,
    runFit,
    outPath,
    algorithm,
    minStates,
    maxStates,
    criterion,
    restarts,
    positional,
  };
}

function main() {
  const argv = process.argv.slice(2);
  if (
    argv.length === 0 ||
    (argv.length === 1 && (argv[0] === "--help" || argv[0] === "-h"))
  ) {
    writeStdoutAndExit(HELP_TEXT, 0);
    return;
  }

  const cmd = argv[0];
  const {
    allowStdin,
    exclusive,
    runFit,
    outPath,
    algorithm,
    minStates,
    maxStates,
    criterion,
    restarts,
    positional,
  } = parseFlags(argv.slice(1));

  if (allowStdin) {
    if (positional.length === 0) {
      positional.unshift("-");
    } else if (
      cmd === "sample" &&
      positional[0] !== "-" &&
      /^\d+$/.test(positional[0])
    ) {
      positional.unshift("-");
    }
  }

  if (positional.length < 1) {
    console.error(`Missing workload JSON file for command '${cmd}'. Use --help.`);
    process.exit(2);
  }

  const core = loadCore();
  const workloadText = readInputText(positional[0], allowStdin);

  if (cmd === "validate") {
    const resStr = core.validate_workload_json(workloadText);
    const parsed = JSON.parse(resStr);
    const code = parsed.ok ? 0 : 2;
    if (outPath && parsed.ok) {
      writeFileOutput(outPath, resStr + "\n", exclusive);
    }
    writeStdoutAndExit(resStr + "\n", code);
  } else if (cmd === "score") {
    const resStr = core.score_workload_json(workloadText);
    const parsed = JSON.parse(resStr);
    const code = parsed.ok ? 0 : 2;
    if (outPath && parsed.ok) {
      writeFileOutput(outPath, resStr + "\n", exclusive);
    }
    writeStdoutAndExit(resStr + "\n", code);
  } else if (cmd === "filter") {
    const resStr = core.filter_workload_json(workloadText);
    const parsed = JSON.parse(resStr);
    const code = parsed.ok ? 0 : 2;
    if (outPath && parsed.ok) {
      writeFileOutput(outPath, resStr + "\n", exclusive);
    }
    writeStdoutAndExit(resStr + "\n", code);
  } else if (cmd === "decode") {
    const resStr = core.decode_workload_json(workloadText, algorithm);
    const parsed = JSON.parse(resStr);
    const code = parsed.ok ? 0 : 2;
    if (outPath && parsed.ok) {
      writeFileOutput(outPath, resStr + "\n", exclusive);
    }
    writeStdoutAndExit(resStr + "\n", code);
  } else if (cmd === "fit") {
    const resStr = core.fit_workload_json(workloadText);
    const parsed = JSON.parse(resStr);
    const code = !parsed.ok ? 2 : parsed.audit.certified ? 0 : 3;
    if (outPath && parsed.ok) {
      writeFileOutput(outPath, resStr + "\n", exclusive);
    }
    writeStdoutAndExit(resStr + "\n", code);
  } else if (cmd === "select") {
    const resStr = core.select_workload_json(
      workloadText,
      minStates,
      maxStates,
      criterion,
      restarts
    );
    const parsed = JSON.parse(resStr);
    const code = !parsed.ok ? 2 : parsed.audit.certified ? 0 : 3;
    if (outPath && parsed.ok) {
      writeFileOutput(outPath, resStr + "\n", exclusive);
    }
    writeStdoutAndExit(resStr + "\n", code);
  } else if (cmd === "sample") {
    if (positional.length < 2) {
      console.error(
        "Usage: sample [--stdin] <workload.json | -> <n_samples> [seed]"
      );
      process.exit(2);
    }
    const nSamples = Number(positional[1]);
    const seed = positional.length >= 3 ? Number(positional[2]) : 42;
    if (
      !Number.isInteger(nSamples) ||
      nSamples <= 0 ||
      !Number.isInteger(seed) ||
      seed < 0
    ) {
      console.error("n_samples must be a positive integer and seed >= 0");
      process.exit(2);
    }
    const resStr = core.sample_workload_json(workloadText, nSamples, seed);
    const parsed = JSON.parse(resStr);
    const code = parsed.ok ? 0 : 2;
    if (outPath && parsed.ok) {
      writeFileOutput(outPath, resStr + "\n", exclusive);
    }
    writeStdoutAndExit(resStr + "\n", code);
  } else if (cmd === "audit") {
    const resStr = core.audit_workload_json(workloadText);
    const parsed = JSON.parse(resStr);
    const code = !parsed.ok ? 2 : parsed.audit.certified ? 0 : 3;
    if (outPath && parsed.ok) {
      writeFileOutput(outPath, resStr + "\n", exclusive);
    }
    writeStdoutAndExit(resStr + "\n", code);
  } else if (cmd === "svg") {
    const out = core.render_svg_from_workload(workloadText, runFit);
    if (!out.startsWith("<svg")) {
      process.stderr.write(out + "\n");
      process.exit(2);
    }
    const dest = outPath || (positional.length >= 2 ? positional[1] : null);
    if (dest) {
      writeFileOutput(dest, out, exclusive);
      process.exit(0);
    } else {
      writeStdoutAndExit(out, 0);
    }
  } else {
    console.error(`Unknown command '${cmd}'. Use --help.`);
    process.exit(2);
  }
}

main();

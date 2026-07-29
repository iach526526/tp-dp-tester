#!/usr/bin/env node
import { existsSync, statSync } from "node:fs";
import { basename, dirname, join, resolve } from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";
import {
  DEFAULT_BENCHMARK,
  DEFAULT_GROUP_SIZES,
  DEFAULT_SERVER,
  DEFAULT_SLURM,
  SHAREGPT_FILENAME,
  SHAREGPT_URL,
  type RunConfig,
} from "./config.js";
import { generateCandidates, validateCandidates } from "./candidates.js";
import { validateDatasetFile, downloadDataset } from "./dataset.js";
import { runAll } from "./runner.js";

const __dirname = dirname(fileURLToPath(import.meta.url));

function usage(): string {
  return [
    "dp-tp-tester — benchmark vLLM DP/TP combinations on Slurm",
    "",
    "Usage:",
    "  dp-tp-tester run --model <model> --total-gpus <N> [options]",
    "  dp-tp-tester list --model <model> --total-gpus <N>",
    "  dp-tp-tester validate-config --config <config.json>",
    "  dp-tp-tester sbatch --config <config.json> --candidate <name> --out <path>",
    "",
    "run options:",
    "  --model <str>             model name or path (required)",
    "  --total-gpus <N>          total GPUs available (required)",
    "  --group-sizes <csv>       e.g. 2,4,8 (default: 2,4,8)",
    "  --partition <str>         Slurm partition (default: dev)",
    "  --account <str>          Slurm account (default: ACD114087)",
    "  --time-limit <hh:mm:ss>  default 01:00:00",
    "  --cpus-per-task <N>      default 32",
    "  --mem <str>              default 128G",
    "  --port <N>               default 8000",
    "  --api-server-count <N>   default 2",
    "  --max-num-seqs <N>       default 256",
    "  --max-num-batched-tokens <N> default 8192",
    "  --gpu-mem-util <f>       default 0.9",
    "  --dataset-name <str>     default sharegpt",
    "  --dataset-path <str>     path to dataset (default: managed install data dir)",
    "  --num-prompts <N>        default 1000",
    "  --request-rate <inf|f>    default inf",
    "  --max-concurrency <N>    default 256",
    "  --output-dir <dir>       default current directory",
    "  --dry-run                generate sbatch, do not submit",
    "  --config <path>          load options from a JSON config file",
    "",
    "Environment:",
    "  DP_TP_DATA_DIR            override managed dataset directory",
  ].join("\n");
}

function parseArgs(argv: string[]): Record<string, string | boolean> {
  const out: Record<string, string | boolean> = {};
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i]!;
    if (a.startsWith("--")) {
      const key = a.slice(2);
      if (key.includes("=")) {
        const [k, v] = key.split("=", 2);
        if (k) out[k] = v ?? "";
      } else {
        const next = argv[i + 1];
        if (next === undefined || next.startsWith("--")) {
          out[key] = true;
        } else {
          out[key] = next;
          i++;
        }
      }
    }
  }
  return out;
}

function num(a: Record<string, string | boolean>, k: string, def: number): number {
  if (k in a && typeof a[k] === "string") return Number(a[k]);
  return def;
}

function str(a: Record<string, string | boolean>, k: string, def: string): string {
  if (k in a && typeof a[k] === "string") return a[k] as string;
  return def;
}

function installDataDir(): string {
  const env = process.env.DP_TP_DATA_DIR;
  if (env) return env;
  return resolve(__dirname, "..", "data");
}

function managedDatasetPath(): string {
  return join(installDataDir(), SHAREGPT_FILENAME);
}

function defaultConfig(): RunConfig {
  return {
    model: "",
    totalGpus: 0,
    groupSizes: DEFAULT_GROUP_SIZES,
    slurm: { ...DEFAULT_SLURM },
    server: { ...DEFAULT_SERVER },
    benchmark: { ...DEFAULT_BENCHMARK },
    outputDir: process.cwd(),
    datasetUrl: SHAREGPT_URL,
    installDataDir: installDataDir(),
  };
}

async function resolveDatasetPath(config: RunConfig, args: Record<string, string | boolean>): Promise<string> {
  const userPath = typeof args["dataset-path"] === "string" ? args["dataset-path"] : "";
  if (userPath) return userPath;
  const managed = managedDatasetPath();
  const v = validateDatasetFile(managed);
  if (v.ok) return managed;
  const wantSharegpt = config.benchmark.datasetName === "sharegpt";
  if (!wantSharegpt) {
    throw new Error(
      `Dataset '${config.benchmark.datasetName}' requires --dataset-path because no managed file exists.`,
    );
  }
  const readline = await import("node:readline/promises");
  const { stdin, stdout } = process;
  const rl = readline.createInterface({ input: stdin, output: stdout });
  try {
    console.log(`Managed dataset not found at: ${managed}`);
    const ans = await rl.question(`Download from ${config.datasetUrl} to this path? [y/N] `);
    if (ans.trim().toLowerCase().startsWith("y")) {
      console.log(`Downloading to temporary file...`);
      const result = await downloadDataset(config.datasetUrl, managed);
      if (!result.ok) throw new Error(`Download failed: ${result.reason}`);
      console.log(`Downloaded ${result.sizeBytes ?? 0} bytes to ${managed}`);
      return managed;
    }
    const custom = await rl.question("Enter existing dataset path: ");
    const path = custom.trim();
    if (!path) throw new Error("No dataset path provided.");
    const vv = validateDatasetFile(path);
    if (!vv.ok) throw new Error(vv.reason);
    return path;
  } finally {
    rl.close();
  }
}

function applyArgsToConfig(config: RunConfig, args: Record<string, string | boolean>): RunConfig {
  const c: RunConfig = {
    ...config,
    slurm: { ...config.slurm },
    server: { ...config.server },
    benchmark: { ...config.benchmark },
  };
  if (typeof args.model === "string") c.model = args.model;
  if (typeof args["total-gpus"] === "string") c.totalGpus = Number(args["total-gpus"]);
  if (typeof args["group-sizes"] === "string") {
    c.groupSizes = (args["group-sizes"] as string)
      .split(",")
      .map((s) => Number(s.trim()))
      .filter((n) => Number.isFinite(n) && n > 0);
  }
  if (typeof args.partition === "string") c.slurm.partition = args.partition;
  if (typeof args.account === "string") c.slurm.account = args.account;
  if (typeof args["time-limit"] === "string") c.slurm.timeLimit = args["time-limit"];
  if (typeof args["cpus-per-task"] === "string") c.slurm.cpusPerTask = Number(args["cpus-per-task"]);
  if (typeof args.mem === "string") c.slurm.memory = args.mem;
  if (typeof args["output-dir"] === "string") c.outputDir = args["output-dir"];
  if (typeof args.port === "string") c.server.port = Number(args.port);
  if (typeof args["api-server-count"] === "string") c.server.apiServerCount = Number(args["api-server-count"]);
  if (typeof args["max-num-seqs"] === "string") c.server.maxNumSeqs = Number(args["max-num-seqs"]);
  if (typeof args["max-num-batched-tokens"] === "string") c.server.maxNumBatchedTokens = Number(args["max-num-batched-tokens"]);
  if (typeof args["gpu-mem-util"] === "string") c.server.gpuMemoryUtilization = Number(args["gpu-mem-util"]);
  if (typeof args["dataset-name"] === "string") c.benchmark.datasetName = args["dataset-name"] as RunConfig["benchmark"]["datasetName"];
  if (typeof args["num-prompts"] === "string") c.benchmark.numPrompts = Number(args["num-prompts"]);
  if (typeof args["request-rate"] === "string") {
    const v = args["request-rate"];
    c.benchmark.requestRate = v === "inf" ? "inf" : Number(v);
  }
  if (typeof args["max-concurrency"] === "string") c.benchmark.maxConcurrency = Number(args["max-concurrency"]);
  return c;
}

async function loadConfigFile(path: string): Promise<RunConfig> {
  const { readFile } = await import("node:fs/promises");
  const raw = await readFile(path, "utf8");
  const parsed = JSON.parse(raw) as Partial<RunConfig>;
  const base = defaultConfig();
  return {
    ...base,
    ...parsed,
    slurm: { ...base.slurm, ...(parsed.slurm ?? {}) },
    server: { ...base.server, ...(parsed.server ?? {}) },
    benchmark: {
      ...base.benchmark,
      ...(parsed.benchmark ?? {}),
      datasetName: (parsed.benchmark?.datasetName ?? base.benchmark.datasetName) as RunConfig["benchmark"]["datasetName"],
    },
    installDataDir: base.installDataDir,
  };
}

async function main(): Promise<void> {
  const argsv = process.argv.slice(2);
  if (argsv.length === 0 || argsv[0] === "--help" || argsv[0] === "-h") {
    console.log(usage());
    process.exit(0);
  }
  const command = argsv[0]!;
  const args = parseArgs(argsv.slice(1));

  if (command === "list") {
    const config = applyArgsToConfig(defaultConfig(), args);
    if (!config.model) throw new Error("--model is required");
    if (!config.totalGpus) throw new Error("--total-gpus is required");
    const cand = generateCandidates(config);
    const errs = validateCandidates(config, cand);
    if (errs.length) {
      console.error(errs.join("\n"));
      process.exit(1);
    }
    console.log(`${cand.length} candidates for model=${config.model} totalGpus=${config.totalGpus} groups=[${config.groupSizes.join(",")}]:`);
    for (const c of cand) {
      console.log(`  ${c.name}\tDP=${c.dpSize}\tTP=${c.tpSize}\tgpus=${c.groupSize}`);
    }
    return;
  }

  if (command === "validate-config") {
    const cfgPath = str(args, "config", "");
    if (!cfgPath) throw new Error("--config <path> required");
    const config = await loadConfigFile(cfgPath);
    const cand = generateCandidates(config);
    const errs = validateCandidates(config, cand);
    if (errs.length) {
      console.error("ERRORS:");
      console.error(errs.join("\n"));
      process.exit(1);
    }
    console.log(`Valid config with ${cand.length} candidates.`);
    for (const c of cand) console.log(`  ${c.name}`);
    return;
  }

  if (command === "sbatch") {
    const cfgPath = str(args, "config", "");
    const candidateName = str(args, "candidate", "");
    const outPath = str(args, "out", "");
    if (!cfgPath || !candidateName || !outPath) {
      console.error("Usage: sbatch --config <path> --candidate <name> --out <path>");
      process.exit(1);
    }
    const config = await loadConfigFile(cfgPath);
    const { renderSbatch } = await import("./sbatch.js");
    const cand = generateCandidates(config).find((c) => c.name === candidateName);
    if (!cand) throw new Error(`Candidate ${candidateName} not found`);
    const { writeFile, mkdir } = await import("node:fs/promises");
    if (existsSync(outPath)) {
      // ok overwrite
    }
    await mkdir(dirname(outPath), { recursive: true });
    const absOut = resolve(dirname(outPath));
    const script = renderSbatch({
      config,
      candidate: cand,
      runDir: absOut,
      logFile: join(absOut, `${cand.name}.log`),
      benchmarkResultDir: join(absOut, "raw"),
      datasetPath: resolve(config.benchmark.datasetPath || managedDatasetPath()),
    });
    await writeFile(outPath, script, { mode: 0o755 });
    console.log(`Wrote sbatch script to ${outPath}`);
    return;
  }

  if (command === "run") {
    let config: RunConfig;
    const cfgPath = str(args, "config", "");
    if (cfgPath) {
      config = await loadConfigFile(cfgPath);
      config = applyArgsToConfig(config, args);
    } else {
      config = applyArgsToConfig(defaultConfig(), args);
    }
    if (!config.model) throw new Error("--model is required");
    if (!config.totalGpus) throw new Error("--total-gpus is required");

    const datasetPath = await resolveDatasetPath(config, args);
    config.benchmark.datasetPath = datasetPath;

    const cand = generateCandidates(config);
    const errs = validateCandidates(config, cand);
    if (errs.length) {
      console.error(errs.join("\n"));
      process.exit(1);
    }
    if (/^\/tmp\/(?!)/.test(config.outputDir)) {
      console.warn(
        `Warning: --output-dir ${config.outputDir} is under /tmp, which on most Slurm clusters is NOT shared between login and compute nodes. Job logs/results written there will not be visible from the runner. Use a shared filesystem path (e.g. $HOME, $WORK, or a project scratch directory).`,
      );
    }

    console.log(`Resolved dataset: ${datasetPath}`);
    console.log(`${cand.length} candidates to run (dryRun=${args["dry-run"] === true}).`);
    for (const c of cand) console.log(`  ${c.name}`);

    const timestamp = new Date().toISOString().replace(/[:.]/g, "-");
    const dryRun = args["dry-run"] === true;
    await runAll(
      config,
      { timestamp, datasetPath, dryRun },
      {
        log: (m) => console.log(m),
        onCandidateStart: (c) => console.log(`\n=== ${c.name} starting ===`),
        onSubmitted: (c, id) => console.log(`[${c.name}] sbatch submitted jobId=${id}`),
        onJobTerminal: (c, s) => console.log(`[${c.name}] job terminal state: ${s}`),
        onResult: (c, r) => {
          console.log(`[${c.name}] status=${r.status}`);
          if (r.metrics && r.metrics.totalTokenThroughput !== null) {
            console.log(`    total token throughput: ${r.metrics.totalTokenThroughput?.toFixed(2)} tok/s`);
          }
          if (r.errorReason) console.log(`    error: ${r.errorReason}`);
        },
      },
    );
    console.log("\nRun complete.");
    return;
  }

  console.error(usage());
  process.exit(1);
}

main().catch((err: unknown) => {
  console.error(`Error: ${err instanceof Error ? err.message : String(err)}`);
  process.exit(1);
});
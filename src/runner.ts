import { mkdir, writeFile, readFile, copyFile } from "node:fs/promises";
import { existsSync } from "node:fs";
import { isAbsolute, join, resolve } from "node:path";
import process from "node:process";
import type { Candidate, CandidateResult, RunConfig } from "./config.js";
import { generateCandidates, validateCandidates } from "./candidates.js";
import { renderSbatch } from "./sbatch.js";
import { parseResultJson, validateBenchmarkSettings } from "./benchmark.js";
import { cancelJob, isSuccess, pollUntilTerminal, queryJob, submitSbatch } from "./slurm.js";
import { validateDatasetFile } from "./dataset.js";

export interface RunPaths {
  runDir: string;
  jobsDir: string;
  logsDir: string;
  rawDir: string;
}

export function buildRunPaths(outputDir: string, timestamp: string): RunPaths {
  const absOutput = isAbsolute(outputDir) ? outputDir : join(process.cwd(), outputDir);
  const runDir = join(absOutput, `runs`, timestamp);
  return {
    runDir,
    jobsDir: join(runDir, "jobs"),
    logsDir: join(runDir, "logs"),
    rawDir: join(runDir, "raw"),
  };
}

export interface RunSummary {
  config: RunConfig;
  timestamp: string;
  candidates: CandidateResult[];
}

export interface RunnerCallbacks {
  onCandidateStart?: (candidate: Candidate) => void;
  onSubmitted?: (candidate: Candidate, jobId: string) => void;
  onJobTerminal?: (candidate: Candidate, state: string) => void;
  onResult?: (candidate: Candidate, result: CandidateResult) => void;
  log?: (msg: string) => void;
}

export async function runAll(
  config: RunConfig,
  opts: { timestamp: string; datasetPath: string; dryRun?: boolean },
  cbs: RunnerCallbacks = {},
): Promise<RunSummary> {
  const log = cbs.log ?? (() => {});
  const paths = buildRunPaths(config.outputDir, opts.timestamp);
  await mkdir(paths.jobsDir, { recursive: true });
  await mkdir(paths.logsDir, { recursive: true });
  await mkdir(paths.rawDir, { recursive: true });

  const candidateErrors = validateCandidates(config, generateCandidates(config));
  if (candidateErrors.length) {
    throw new Error(`Candidate validation failed:\n${candidateErrors.join("\n")}`);
  }
  const benchErrors = validateBenchmarkSettings(config.benchmark);
  if (benchErrors.length) {
    throw new Error(`Benchmark validation failed:\n${benchErrors.join("\n")}`);
  }

  const ds = validateDatasetFile(opts.datasetPath);
  if (!ds.ok) {
    throw new Error(`Dataset validation failed: ${ds.reason}`);
  }

  const candidates = generateCandidates(config);
  await writeFile(
    join(paths.runDir, "config.json"),
    JSON.stringify({ config, timestamp: opts.timestamp, candidates }, null, 2),
  );

  const results: CandidateResult[] = [];
  for (const candidate of candidates) {
    cbs.onCandidateStart?.(candidate);
    const absDatasetPath = isAbsolute(opts.datasetPath) ? opts.datasetPath : resolve(opts.datasetPath);
    const result = await runCandidate(config, candidate, paths, absDatasetPath, opts.dryRun ?? false, cbs, log);
    results.push(result);
    cbs.onResult?.(candidate, result);
    await writeSummary(paths.runDir, { config, timestamp: opts.timestamp, candidates: results });
  }

  await writeSummary(paths.runDir, { config, timestamp: opts.timestamp, candidates: results });
  await writeSummaryMd(paths.runDir, { config, timestamp: opts.timestamp, candidates: results });
  return { config, timestamp: opts.timestamp, candidates: results };
}

async function runCandidate(
  config: RunConfig,
  candidate: Candidate,
  paths: RunPaths,
  datasetPath: string,
  dryRun: boolean,
  cbs: RunnerCallbacks,
  log: (m: string) => void,
): Promise<CandidateResult> {
  const sbatchPath = join(paths.jobsDir, `${candidate.name}.sbatch`);
  const logPath = join(paths.logsDir, `${candidate.name}.log`);
  const rawResultPath = join(paths.rawDir, `${candidate.name}.json`);
  const benchResultDir = paths.rawDir;

  const script = renderSbatch({
    config,
    candidate,
    runDir: paths.runDir,
    logFile: logPath,
    benchmarkResultDir: benchResultDir,
    datasetPath,
  });
  await writeFile(sbatchPath, script, { mode: 0o755 });

  if (dryRun) {
    log(`[dry-run] ${candidate.name}: script written to ${sbatchPath}, not submitted.`);
    return {
      candidate,
      status: "completed",
      sbatchPath,
      logPath,
      rawResultPath,
    };
  }

  let jobId: string;
  try {
    const submit = await submitSbatch(sbatchPath);
    jobId = submit.jobId;
    cbs.onSubmitted?.(candidate, jobId);
  } catch (err) {
    return {
      candidate,
      status: "failed",
      errorStage: "submit",
      errorReason: (err as Error).message,
      sbatchPath,
      logPath,
    };
  }

  const info = await pollUntilTerminal(jobId, { intervalSec: 15, timeoutSec: 3600 });
  cbs.onJobTerminal?.(candidate, info.state);
  if (!isSuccess(info.state)) {
    return {
      candidate,
      status: "failed",
      errorStage: "startup-or-bench",
      errorReason: `Slurm job ${jobId} ended in state ${info.state}: ${info.stateReason ?? ""}`,
      jobId,
      sbatchPath,
      logPath,
    };
  }

  let startupSeconds: number | undefined;
  try {
    const logText = await readFile(logPath, "utf8").catch(() => "");
    const m = logText.match(/Startup seconds:\s*(\d+)/);
    if (m && m[1]) startupSeconds = Number(m[1]);
  } catch {
    // ignore
  }

  if (!existsSync(rawResultPath)) {
    return {
      candidate,
      status: "failed",
      errorStage: "collect",
      errorReason: `Slurm job ${jobId} succeeded but result file ${rawResultPath} is missing.`,
      jobId,
      sbatchPath,
      logPath,
      rawResultPath,
      startupSeconds,
    };
  }

  let metrics;
  try {
    const raw = await readFile(rawResultPath, "utf8");
    const parsed: unknown = JSON.parse(raw);
    metrics = parseResultJson(parsed);
  } catch (err) {
    return {
      candidate,
      status: "failed",
      errorStage: "collect",
      errorReason: `Failed to parse result JSON: ${(err as Error).message}`,
      jobId,
      sbatchPath,
      logPath,
      rawResultPath,
      startupSeconds,
    };
  }

  return {
    candidate,
    status: "completed",
    jobId,
    metrics,
    startupSeconds,
    sbatchPath,
    logPath,
    rawResultPath,
  };
}

async function writeSummary(runDir: string, summary: RunSummary): Promise<void> {
  await writeFile(join(runDir, "summary.json"), JSON.stringify(summary, null, 2));
}

async function writeSummaryMd(runDir: string, summary: RunSummary): Promise<void> {
  const lines: string[] = [];
  lines.push(`# Run summary: ${summary.timestamp}`);
  lines.push("");
  lines.push(`- Model: ${summary.config.model}`);
  lines.push(`- Total GPUs: ${summary.config.totalGpus}`);
  lines.push(`- Group sizes: ${summary.config.groupSizes.join(", ")}`);
  lines.push("");
  lines.push("## Candidates");
  lines.push("");
  lines.push("| Candidate | DP | TP | Status | JobID | Startup(s) | req/s | tok/s | TTFT mean (ms) |");
  lines.push("|---|---|---|---|---|---|---|---|---|");
  for (const r of summary.candidates) {
    const m = r.metrics;
    const req = m?.requestThroughput?.toFixed(2) ?? "-";
    const tt = m?.totalTokenThroughput?.toFixed(2) ?? "-";
    const ttft = m?.meanTtftMs?.toFixed(2) ?? "-";
    lines.push(
      `| ${r.candidate.name} | ${r.candidate.dpSize} | ${r.candidate.tpSize} | ${r.status} | ${r.jobId ?? "-"} | ${r.startupSeconds ?? "-"} | ${req} | ${tt} | ${ttft} |`,
    );
  }
  lines.push("");
  await writeFile(join(runDir, "summary.md"), lines.join("\n"));
}

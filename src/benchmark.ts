import type { BenchmarkMetrics, BenchmarkSettings, Candidate, RequestRate } from "./config.js";

export interface BuiltBenchmarkCommand {
  argv: string[];
  resultDir: string;
  resultFilename: string;
}

export function buildBenchmarkArgv(opts: {
  model: string;
  port: number;
  datasetPath: string;
  benchmark: BenchmarkSettings;
  candidate: Candidate;
  resultDir: string;
}): BuiltBenchmarkCommand {
  const { model, port, datasetPath, benchmark, candidate, resultDir } = opts;
  const argv: string[] = ["vllm", "bench", "serve"];
  argv.push("--backend", "vllm");
  argv.push("--model", model);
  argv.push("--base-url", `http://127.0.0.1:${port}`);
  argv.push("--endpoint", "/v1/completions");
  argv.push("--dataset-name", benchmark.datasetName);
  argv.push("--dataset-path", datasetPath);
  argv.push("--num-prompts", String(benchmark.numPrompts));
  argv.push("--request-rate", formatRequestRate(benchmark.requestRate));
  argv.push("--max-concurrency", String(benchmark.maxConcurrency));
  argv.push("--save-result");
  if (benchmark.saveDetailed) argv.push("--save-detailed");
  const resultFilename = `${candidate.name}.json`;
  argv.push("--result-dir", resultDir);
  argv.push("--result-filename", resultFilename);
  if (benchmark.seed !== undefined) argv.push("--seed", String(benchmark.seed));
  if (benchmark.burstiness !== undefined && benchmark.requestRate !== "inf") {
    argv.push("--burstiness", String(benchmark.burstiness));
  }
  if (benchmark.temperature !== undefined) argv.push("--temperature", String(benchmark.temperature));
  if (benchmark.topP !== undefined) argv.push("--top-p", String(benchmark.topP));
  if (benchmark.topK !== undefined) argv.push("--top-k", String(benchmark.topK));
  return { argv, resultDir, resultFilename };
}

export function formatRequestRate(rate: RequestRate): string {
  return rate === "inf" ? "inf" : String(rate);
}

const NUMERIC_METRIC_KEYS: Record<string, keyof BenchmarkMetrics> = {
  "Successful requests": "successfulRequests",
  "Failed requests": "failedRequests",
  "Benchmark duration (s)": "benchmarkDurationSeconds",
  "Request throughput (req/s)": "requestThroughput",
  "Total input tokens": "inputTokenCount",
  "Total generated tokens": "outputTokenCount",
  "Output token throughput (tok/s)": "outputTokenThroughput",
  "Total token throughput (tok/s)": "totalTokenThroughput",
  "Mean TTFT (ms)": "meanTtftMs",
  "Median TTFT (ms)": "medianTtftMs",
  "P99 TTFT (ms)": "p99TtftMs",
  "Mean TPOT (ms)": "meanTpotMs",
  "Median TPOT (ms)": "medianTpotMs",
  "P99 TPOT (ms)": "p99TpotMs",
  "Mean ITL (ms)": "meanItlMs",
  "Median ITL (ms)": "medianItlMs",
  "P99 ITL (ms)": "p99ItlMs",
};

export function emptyMetrics(): BenchmarkMetrics {
  return {
    successfulRequests: null,
    failedRequests: null,
    benchmarkDurationSeconds: null,
    requestThroughput: null,
    inputTokenCount: null,
    outputTokenCount: null,
    outputTokenThroughput: null,
    totalTokenThroughput: null,
    meanTtftMs: null,
    medianTtftMs: null,
    p99TtftMs: null,
    meanTpotMs: null,
    medianTpotMs: null,
    p99TpotMs: null,
    meanItlMs: null,
    medianItlMs: null,
    p99ItlMs: null,
  };
}

export function parseConsoleMetrics(consoleText: string): BenchmarkMetrics {
  const m = emptyMetrics();
  for (const line of consoleText.split(/\r?\n/)) {
    const idx = line.indexOf(":");
    if (idx < 0) continue;
    const key = line.slice(0, idx).trim();
    const valStr = line.slice(idx + 1).trim();
    const field = NUMERIC_METRIC_KEYS[key];
    if (!field) continue;
    const num = Number(valStr.replace(/,/g, ""));
    if (!Number.isNaN(num)) {
      m[field] = num;
    }
  }
  return m;
}

const RESULT_FILE_KEYS: Record<string, keyof BenchmarkMetrics> = {
  successful_requests: "successfulRequests",
  failed_requests: "failedRequests",
  benchmark_duration_seconds: "benchmarkDurationSeconds",
  request_throughput: "requestThroughput",
  total_input_tokens: "inputTokenCount",
  total_output_tokens: "outputTokenCount",
  output_throughput: "outputTokenThroughput",
  total_throughput: "totalTokenThroughput",
  mean_ttft_ms: "meanTtftMs",
  median_ttft_ms: "medianTtftMs",
  p99_ttft_ms: "p99TtftMs",
  mean_tpot_ms: "meanTpotMs",
  median_tpot_ms: "medianTpotMs",
  p99_tpot_ms: "p99TpotMs",
  mean_itl_ms: "meanItlMs",
  median_itl_ms: "medianItlMs",
  p99_itl_ms: "p99ItlMs",
};

export function parseResultJson(raw: unknown): BenchmarkMetrics {
  const m = emptyMetrics();
  if (typeof raw !== "object" || raw === null) return m;
  const obj = raw as Record<string, unknown>;
  for (const [k, field] of Object.entries(RESULT_FILE_KEYS)) {
    if (k in obj) {
      const v = obj[k];
      if (typeof v === "number" && Number.isFinite(v)) {
        m[field] = v;
      }
    }
  }
  return m;
}

export function validateBenchmarkSettings(b: BenchmarkSettings): string[] {
  const errors: string[] = [];
  if (!Number.isInteger(b.numPrompts) || (b.numPrompts <= 0 && b.numPrompts !== -1)) {
    errors.push("numPrompts must be a positive integer (or -1 for datasets that allow it).");
  }
  if (b.maxConcurrency !== undefined && (!Number.isInteger(b.maxConcurrency) || b.maxConcurrency <= 0)) {
    errors.push("maxConcurrency must be a positive integer.");
  }
  if (b.requestRate !== "inf" && (typeof b.requestRate !== "number" || b.requestRate <= 0 || !Number.isFinite(b.requestRate))) {
    errors.push("requestRate must be 'inf' or a finite positive number.");
  }
  if (b.burstiness !== undefined && b.burstiness <= 0) {
    errors.push("burstiness must be > 0.");
  }
  if (b.temperature !== undefined && b.temperature < 0) {
    errors.push("temperature must be >= 0.");
  }
  if (b.topP !== undefined && (b.topP < 0 || b.topP > 1)) {
    errors.push("topP must be in [0,1].");
  }
  if (b.topK !== undefined && b.topK < -1) {
    errors.push("topK must be >= -1.");
  }
  const needsPath: BenchmarkSettings["datasetName"][] = ["sharegpt", "custom", "custom_audio", "custom_image", "spec_bench", "speed_bench", "sonnet"];
  if (needsPath.includes(b.datasetName) && !b.datasetPath) {
    errors.push(`datasetPath is required for dataset ${b.datasetName}.`);
  }
  return errors;
}

import { describe, it, expect } from "vitest";
import {
  candidatesForGroupSize,
  divisorsOf,
  generateCandidates,
  validateCandidates,
} from "../src/candidates.js";
import { DEFAULT_BENCHMARK, DEFAULT_GROUP_SIZES, DEFAULT_SERVER, DEFAULT_SLURM, type RunConfig } from "../src/config.js";
import { buildBenchmarkArgv, formatRequestRate, parseConsoleMetrics, parseResultJson, validateBenchmarkSettings } from "../src/benchmark.js";
import { renderSbatch } from "../src/sbatch.js";

function baseConfig(): RunConfig {
  return {
    model: "google/gemma-3-12b-it",
    totalGpus: 8,
    groupSizes: DEFAULT_GROUP_SIZES,
    slurm: { ...DEFAULT_SLURM },
    server: { ...DEFAULT_SERVER },
    benchmark: { ...DEFAULT_BENCHMARK, datasetPath: "/tmp/ShareGPT.json" },
    outputDir: "/tmp/out",
    datasetUrl: "",
    installDataDir: "/tmp/data",
  };
}

describe("divisorsOf", () => {
  it("lists divisors including 1 and n", () => {
    expect(divisorsOf(1)).toEqual([1]);
    expect(divisorsOf(2)).toEqual([1, 2]);
    expect(divisorsOf(4)).toEqual([1, 2, 4]);
    expect(divisorsOf(8)).toEqual([1, 2, 4, 8]);
  });
});

describe("candidatesForGroupSize", () => {
  it("returns the documented default sets", () => {
    expect(candidatesForGroupSize(2)).toEqual([[1, 2], [2, 1]]);
    expect(candidatesForGroupSize(4)).toEqual([[1, 4], [2, 2], [4, 1]]);
    expect(candidatesForGroupSize(8)).toEqual([[1, 8], [2, 4], [4, 2], [8, 1]]);
  });
  it("falls back to divisor pairs for non-default sizes", () => {
    expect(candidatesForGroupSize(16)).toContainEqual([4, 4]);
  });
});

describe("generateCandidates", () => {
  it("skips group sizes exceeding total GPUs", () => {
    const cfg = baseConfig();
    cfg.totalGpus = 4;
    cfg.groupSizes = [2, 4, 8];
    const cand = generateCandidates(cfg);
    const names = cand.map((c) => c.candidate?.name ?? c.name);
    expect(names).not.toContain("g8-dp1-tp8");
    expect(names).toContain("g4-dp2-tp2");
  });
  it("produces dp*tp = groupSize for every candidate", () => {
    const cfg = baseConfig();
    const cand = generateCandidates(cfg);
    for (const c of cand) {
      expect(c.dpSize * c.tpSize).toBe(c.groupSize);
    }
  });
});

describe("validateCandidates", () => {
  it("returns an error when group sizes all exceed total GPUs", () => {
    const cfg = baseConfig();
    cfg.totalGpus = 1;
    cfg.groupSizes = [2, 4];
    const cand = generateCandidates(cfg);
    const errs = validateCandidates(cfg, cand);
    expect(errs.length).toBeGreaterThan(0);
  });
});

describe("validateBenchmarkSettings", () => {
  const withPath = { ...DEFAULT_BENCHMARK, datasetPath: "/tmp/ShareGPT.json" };
  it("accepts default benchmark profile", () => {
    expect(validateBenchmarkSettings(withPath)).toEqual([]);
  });
  it("requires a path for sharegpt", () => {
    const errs = validateBenchmarkSettings({ ...DEFAULT_BENCHMARK, datasetPath: "" });
    expect(errs.some((e) => e.includes("datasetPath"))).toBe(true);
  });
  it("rejects non-positive numPrompts", () => {
    const errs = validateBenchmarkSettings({ ...withPath, numPrompts: 0 });
    expect(errs.some((e) => e.includes("numPrompts"))).toBe(true);
  });
  it("accepts requestRate inf or positive numbers", () => {
    expect(validateBenchmarkSettings({ ...withPath, requestRate: "inf" })).toEqual([]);
    expect(validateBenchmarkSettings({ ...withPath, requestRate: 5 }).some((e) => e.includes("requestRate"))).toBe(false);
    expect(validateBenchmarkSettings({ ...withPath, requestRate: -1 }).some((e) => e.includes("requestRate"))).toBe(true);
  });
});

describe("formatRequestRate", () => {
  it("emits 'inf' for infinite", () => {
    expect(formatRequestRate("inf")).toBe("inf");
  });
  it("stringifies numeric rates", () => {
    expect(formatRequestRate(10)).toBe("10");
  });
});

describe("buildBenchmarkArgv", () => {
  it("includes connection, model, dataset, workload, output flags in deterministic order", () => {
    const cfg = baseConfig();
    const { argv } = buildBenchmarkArgv({
      model: cfg.model,
      port: cfg.server.port,
      datasetPath: cfg.benchmark.datasetPath,
      benchmark: cfg.benchmark,
      candidate: { groupSize: 2, dpSize: 2, tpSize: 1, name: "g2-dp2-tp1" },
      resultDir: "/tmp/raw",
    });
    const joined = argv.join(" ");
    expect(argv.slice(0, 3)).toEqual(["vllm", "bench", "serve"]);
    expect(joined).toContain("--backend vllm");
    expect(joined).toContain("--endpoint /v1/completions");
    expect(joined).toContain("--dataset-name sharegpt");
    expect(joined).toContain("--num-prompts 1000");
    expect(joined).toContain("--request-rate inf");
    expect(joined).toContain("--max-concurrency 256");
    expect(joined).toContain("--save-result");
    expect(joined).toContain("--save-detailed");
    expect(joined).toContain("--result-filename g2-dp2-tp1.json");
    // burstiness should be omitted when request-rate is inf
    expect(joined).not.toContain("--burstiness");
  });
  it("emits burstiness only for finite request rate", () => {
    const cfg = baseConfig();
    const { argv } = buildBenchmarkArgv({
      model: cfg.model,
      port: cfg.server.port,
      datasetPath: cfg.benchmark.datasetPath,
      benchmark: { ...cfg.benchmark, requestRate: 10, burstiness: 1.5 },
      candidate: { groupSize: 2, dpSize: 2, tpSize: 1, name: "g2-dp2-tp1" },
      resultDir: "/tmp/raw",
    });
    expect(argv.join(" ")).toContain("--burstiness 1.5");
  });
});

describe("parseConsoleMetrics", () => {
  it("extracts the documented vLLM bench console metrics", () => {
    const text = [
      "============ Serving Benchmark Result ============",
      "Successful requests:                     10",
      "Benchmark duration (s):                  5.78",
      "Total input tokens:                      1369",
      "Total generated tokens:                  2212",
      "Request throughput (req/s):              1.73",
      "Output token throughput (tok/s):         382.89",
      "Total token throughput (tok/s):          619.85",
      "---------------Time to First Token----------------",
      "Mean TTFT (ms):                          71.54",
      "Median TTFT (ms):                        73.88",
      "P99 TTFT (ms):                           79.49",
      "-----Time per Output Token (excl. 1st token)------",
      "Mean TPOT (ms):                          7.91",
      "Median TPOT (ms):                        7.96",
      "P99 TPOT (ms):                           8.03",
      "---------------Inter-token Latency----------------",
      "Mean ITL (ms):                           7.74",
      "Median ITL (ms):                         7.70",
      "P99 ITL (ms):                            8.39",
      "==================================================",
    ].join("\n");
    const m = parseConsoleMetrics(text);
    expect(m.successfulRequests).toBe(10);
    expect(m.benchmarkDurationSeconds).toBeCloseTo(5.78, 2);
    expect(m.totalTokenThroughput).toBeCloseTo(619.85, 2);
    expect(m.meanTtftMs).toBeCloseTo(71.54, 2);
    expect(m.p99ItlMs).toBeCloseTo(8.39, 2);
  });
});

describe("parseResultJson", () => {
  it("maps snake_case keys to normalized metric fields", () => {
    const raw = {
      successful_requests: 10,
      failed_requests: 0,
      benchmark_duration_seconds: 5.78,
      request_throughput: 1.73,
      total_throughput: 619.85,
      mean_ttft_ms: 71.54,
      p99_itl_ms: 8.39,
    };
    const m = parseResultJson(raw);
    expect(m.successfulRequests).toBe(10);
    expect(m.totalTokenThroughput).toBeCloseTo(619.85, 2);
    expect(m.meanTtftMs).toBeCloseTo(71.54, 2);
    expect(m.p99ItlMs).toBeCloseTo(8.39, 2);
    expect(m.failedRequests).toBe(0);
  });
  it("leaves unavailable metrics as null", () => {
    const m = parseResultJson({ successful_requests: 5 });
    expect(m.totalTokenThroughput).toBeNull();
    expect(m.p99TpotMs).toBeNull();
  });
});

describe("renderSbatch", () => {
  it("produces a valid sbatch header matching ref.sh defaults", () => {
    const cfg = baseConfig();
    const script = renderSbatch({
      config: cfg,
      candidate: { groupSize: 4, dpSize: 2, tpSize: 2, name: "g4-dp2-tp2" },
      runDir: "/tmp/run",
      logFile: "/tmp/run/logs/g4-dp2-tp2.log",
      benchmarkResultDir: "/tmp/run/raw",
      datasetPath: "/tmp/ShareGPT.json",
    });
    expect(script).toContain("#SBATCH --gres=gpu:4");
    expect(script).toContain("#SBATCH --account=ACD114087");
    expect(script).toContain("#SBATCH --partition=dev");
    expect(script).toContain("#SBATCH --cpus-per-task=32");
    expect(script).toContain('#SBATCH --mem=128G');
    expect(script).toContain("#SBATCH --time=01:00:00");
    expect(script).toContain('module load cuda/12.6');
    expect(script).toContain('--data-parallel-size "$DP_SIZE"');
    expect(script).toContain('--tensor-parallel-size "$TP_SIZE"');
    expect(script).toContain("vllm bench serve");
    expect(script).toContain("--dataset-name sharegpt");
    expect(script).toContain("--dataset-path \"/tmp/ShareGPT.json\"");
  });
  it("sets gres=gpu to the candidate group size, not the total GPUs", () => {
    const cfg = baseConfig();
    const script = renderSbatch({
      config: cfg,
      candidate: { groupSize: 2, dpSize: 1, tpSize: 2, name: "g2-dp1-tp2" },
      runDir: "/tmp/run",
      logFile: "/tmp/run/logs/x.log",
      benchmarkResultDir: "/tmp/run/raw",
      datasetPath: "/tmp/ShareGPT.json",
    });
    expect(script).toContain("#SBATCH --gres=gpu:2");
    expect(script).not.toContain("#SBATCH --gres=gpu:8");
  });
});
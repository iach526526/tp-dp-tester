export interface SlurmSettings {
  account: string;
  partition: string;
  nodes: number;
  ntasks: number;
  cpusPerTask: number;
  memory: string;
  timeLimit: string;
  jobName: string;
}

export interface VllmServerSettings {
  port: number;
  apiServerCount: number;
  maxNumSeqs: number;
  maxNumBatchedTokens: number;
  gpuMemoryUtilization: number;
  cudaModule: string;
  vllmWorkDir: string;
  vllmVenvDir: string;
  extraServeArgs: string[];
}

export type DatasetName =
  | "sharegpt"
  | "custom"
  | "custom_audio"
  | "custom_image"
  | "hf"
  | "spec_bench"
  | "speed_bench"
  | "sonnet"
  | "random"
  | "random-mm"
  | "prefix_repetition";

export type RequestRate = "inf" | number;

export interface BenchmarkSettings {
  datasetName: DatasetName;
  datasetPath: string;
  numPrompts: number;
  requestRate: RequestRate;
  maxConcurrency: number;
  burstiness?: number;
  temperature?: number;
  topP?: number;
  topK?: number;
  saveDetailed: boolean;
  seed?: number;
}

export interface RunConfig {
  model: string;
  totalGpus: number;
  groupSizes: number[];
  slurm: SlurmSettings;
  server: VllmServerSettings;
  benchmark: BenchmarkSettings;
  outputDir: string;
  datasetUrl: string;
  installDataDir: string;
  vllmVersion?: string;
}

export interface Candidate {
  groupSize: number;
  dpSize: number;
  tpSize: number;
  name: string;
}

export interface CandidateResult {
  candidate: Candidate;
  jobId?: string;
  status: "pending" | "submitted" | "running" | "completed" | "failed" | "cancelled";
  errorStage?: "submit" | "startup" | "benchmark" | "collect" | "startup-or-bench";
  errorReason?: string;
  metrics?: BenchmarkMetrics;
  startupSeconds?: number;
  rawResultPath?: string;
  sbatchPath?: string;
  logPath?: string;
}

export interface BenchmarkMetrics {
  successfulRequests: number | null;
  failedRequests: number | null;
  benchmarkDurationSeconds: number | null;
  requestThroughput: number | null;
  inputTokenCount: number | null;
  outputTokenCount: number | null;
  outputTokenThroughput: number | null;
  totalTokenThroughput: number | null;
  meanTtftMs: number | null;
  medianTtftMs: number | null;
  p99TtftMs: number | null;
  meanTpotMs: number | null;
  medianTpotMs: number | null;
  p99TpotMs: number | null;
  meanItlMs: number | null;
  medianItlMs: number | null;
  p99ItlMs: number | null;
}

export const DEFAULT_SLURM: SlurmSettings = {
  account: "ACD114087",
  partition: "dev",
  nodes: 1,
  ntasks: 1,
  cpusPerTask: 32,
  memory: "128G",
  timeLimit: "01:00:00",
  jobName: "vllm-dp-tp-test",
};

export const DEFAULT_SERVER: VllmServerSettings = {
  port: 8000,
  apiServerCount: 2,
  maxNumSeqs: 256,
  maxNumBatchedTokens: 8192,
  gpuMemoryUtilization: 0.9,
  cudaModule: "cuda/12.6",
  vllmWorkDir: `${process.env.HOME ?? ""}/vllm`,
  vllmVenvDir: `${process.env.HOME ?? ""}/vllm/.venv`,
  extraServeArgs: ["--enable-prefix-caching"],
};

export const DEFAULT_BENCHMARK: BenchmarkSettings = {
  datasetName: "sharegpt",
  datasetPath: "",
  numPrompts: 1000,
  requestRate: "inf",
  maxConcurrency: 256,
  saveDetailed: true,
};

export const DEFAULT_GROUP_SIZES = [2, 4, 8];

export const SHAREGPT_URL =
  "https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json";

export const SHAREGPT_FILENAME = "ShareGPT_V3_unfiltered_cleaned_split.json";

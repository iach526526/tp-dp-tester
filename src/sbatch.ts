import type { Candidate, RunConfig } from "./config.js";

export interface SbatchRenderInput {
  config: RunConfig;
  candidate: Candidate;
  runDir: string;
  logFile: string;
  benchmarkResultDir: string;
  datasetPath: string;
}

export function renderSbatch(input: SbatchRenderInput): string {
  const { config, candidate, runDir, logFile, benchmarkResultDir, datasetPath } = input;
  const s = config.slurm;
  const v = config.server;

  const lines: string[] = [];
  lines.push("#!/usr/bin/env bash");
  lines.push(`#SBATCH --job-name=${s.jobName}-${candidate.name}`);
  lines.push(`#SBATCH --account=${s.account}`);
  lines.push(`#SBATCH --partition=${s.partition}`);
  lines.push(`#SBATCH --nodes=${s.nodes}`);
  lines.push(`#SBATCH --ntasks=${s.ntasks}`);
  lines.push(`#SBATCH --gres=gpu:${candidate.groupSize}`);
  lines.push(`#SBATCH --cpus-per-task=${s.cpusPerTask}`);
  lines.push(`#SBATCH --mem=${s.memory}`);
  lines.push(`#SBATCH --time=${s.timeLimit}`);
  lines.push(`#SBATCH --output=${logFile}`);
  lines.push(`#SBATCH --error=${logFile}`);
  lines.push("");
  lines.push("set -euo pipefail");
  lines.push("");
  lines.push("mkdir -p logs");
  lines.push("");
  lines.push("module purge");
  lines.push(`module load ${v.cudaModule}`);
  lines.push("");
  lines.push(`cd "${v.vllmWorkDir}"`);
  lines.push("source .venv/bin/activate");
  lines.push("");
  lines.push(`export HF_HOME="$HOME/.cache/huggingface"`);
  lines.push(`export TRANSFORMERS_CACHE="$HF_HOME"`);
  lines.push(`export VLLM_WORKER_MULTIPROC_METHOD=spawn`);
  lines.push(`export TOKENIZERS_PARALLELISM=false`);
  lines.push("");
  lines.push(`MODEL="${config.model}"`);
  lines.push(`PORT="${v.port}"`);
  lines.push(`DP_SIZE="${candidate.dpSize}"`);
  lines.push(`TP_SIZE="${candidate.tpSize}"`);
  lines.push(`API_SERVER_COUNT="${v.apiServerCount}"`);
  lines.push(`MAX_NUM_SEQS="${v.maxNumSeqs}"`);
  lines.push(`MAX_NUM_BATCHED_TOKENS="${v.maxNumBatchedTokens}"`);
  lines.push(`GPU_MEMORY_UTILIZATION="${v.gpuMemoryUtilization}"`);
  lines.push("");
  lines.push('echo "==== Job info ===="');
  lines.push('echo "Job ID: ${SLURM_JOB_ID}"');
  lines.push('echo "Node: $(hostname)"');
  lines.push('echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"');
  lines.push('echo "MODEL=${MODEL}"');
  lines.push('echo "PORT=${PORT}"');
  lines.push('echo "DP_SIZE=${DP_SIZE}"');
  lines.push('echo "TP_SIZE=${TP_SIZE}"');
  lines.push("");
  lines.push('echo "==== GPU info ===="');
  lines.push("nvidia-smi");
  lines.push("");
  lines.push('START_TS="$(date +%s)"');
  lines.push("");
  lines.push('echo "==== Start vLLM DP server ===="');
  const serveArgs = [
    "vllm serve \"$MODEL\"",
    "--host 0.0.0.0",
    "--port \"$PORT\"",
    "--data-parallel-size \"$DP_SIZE\"",
    "--tensor-parallel-size \"$TP_SIZE\"",
    "--api-server-count \"$API_SERVER_COUNT\"",
    "--gpu-memory-utilization \"$GPU_MEMORY_UTILIZATION\"",
    ...v.extraServeArgs,
    "--max-num-seqs \"$MAX_NUM_SEQS\"",
    "--max-num-batched-tokens \"$MAX_NUM_BATCHED_TOKENS\"",
  ];
  const vllmPidVar = "VLLM_PID";
  lines.push(`${serveArgs.join(" \\\n  ")} &`);
  lines.push(`${vllmPidVar}=$!`);
  lines.push("");
  lines.push('echo "vllm pid: $' + vllmPidVar + '"');
  lines.push("");
  lines.push('echo "==== Wait for server readiness ===="');
  lines.push("READY=0");
  lines.push("for i in $(seq 1 120); do");
  lines.push("  if curl -fsS \"http://127.0.0.1:${PORT}/health\" >/dev/null 2>&1; then");
  lines.push("    READY=1");
  lines.push("    break");
  lines.push("  fi");
  lines.push("  if ! kill -0 \"${" + vllmPidVar + "}\" 2>/dev/null; then");
  lines.push('    echo "vLLM process exited before becoming ready"');
  lines.push("    exit 1");
  lines.push("  fi");
  lines.push("  sleep 5");
  lines.push("done");
  lines.push('if [ "$READY" -ne 1 ]; then');
  lines.push('  echo "vLLM server did not become ready within timeout"');
  lines.push("  kill \"${" + vllmPidVar + "}\" 2>/dev/null || true");
  lines.push("  exit 1");
  lines.push("fi");
  lines.push('NOW_TS="$(date +%s)"');
  lines.push('echo "==== Startup seconds: $((NOW_TS - START_TS)) ===="');
  lines.push("");
  lines.push('echo "==== Run benchmark ===="');
  lines.push(`mkdir -p "${benchmarkResultDir}"`);
  const benchCmd = buildBenchmarkCommandInline(config, datasetPath, candidate, benchmarkResultDir);
  lines.push(`${benchCmd}`);
  lines.push("BENCH_RC=$?");
  lines.push("");
  lines.push('echo "==== Stop vLLM ===="');
  lines.push("kill \"${" + vllmPidVar + "}\" 2>/dev/null || true");
  lines.push("wait \"${" + vllmPidVar + "}\" 2>/dev/null || true");
  lines.push("");
  lines.push('echo "==== Benchmark exit code: ${BENCH_RC} ===="');
  lines.push('exit "${BENCH_RC}"');
  lines.push("");
  return lines.join("\n");
}

function buildBenchmarkCommandInline(
  config: RunConfig,
  datasetPath: string,
  candidate: Candidate,
  resultDir: string,
): string {
  const b = config.benchmark;
  const args: string[] = [
    "vllm bench serve",
    "--backend vllm",
    `--model "${config.model}"`,
    `--base-url http://127.0.0.1:${config.server.port}`,
    "--endpoint /v1/completions",
    `--dataset-name ${b.datasetName}`,
    `--dataset-path "${datasetPath}"`,
    `--num-prompts ${b.numPrompts}`,
    `--request-rate ${b.requestRate}`,
    `--max-concurrency ${b.maxConcurrency}`,
    "--save-result",
  ];
  if (b.saveDetailed) args.push("--save-detailed");
  args.push(`--result-dir "${resultDir}"`);
  args.push(`--result-filename ${candidate.name}.json`);
  if (b.seed !== undefined) args.push(`--seed ${b.seed}`);
  if (b.burstiness !== undefined && b.requestRate !== "inf") {
    args.push(`--burstiness ${b.burstiness}`);
  }
  if (b.temperature !== undefined) args.push(`--temperature ${b.temperature}`);
  if (b.topP !== undefined) args.push(`--top-p ${b.topP}`);
  if (b.topK !== undefined) args.push(`--top-k ${b.topK}`);
  return args.join(" \\\n  ");
}

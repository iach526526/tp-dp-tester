---
name: vllm-benchmark-parameters
description: Design, implement, or review vLLM benchmark parameters for the DP/TP Tester. Use when adding TUI benchmark options, mapping configuration to `vllm bench serve` or `vllm bench throughput`, validating parameter combinations, generating benchmark commands, or parsing benchmark result files.
---

# vLLM Benchmark Parameters

## Workflow

1. Read [benchmark-methods.md](references/benchmark-methods.md) for the relevant benchmark mode or dataset.
2. Choose `serve` for testing the Slurm-hosted OpenAI-compatible server.
3. Use `throughput` only for explicitly requested offline engine benchmarks.
4. Add each option to the typed config, TUI control, validator, command builder, persisted config, and tests.
5. Generate commands as argument arrays. Never construct a shell command by concatenating user input.
6. Enable machine-readable result output and parse the result file. Treat console output as display or diagnostic text only.
7. Preserve the exact benchmark settings with every candidate result so DP/TP comparisons are reproducible.

## Default Serve Profile

- Command: `vllm bench serve`
- Backend: `vllm`
- Endpoint: `/v1/completions`
- Dataset: `sharegpt`
- Request rate: `inf`
- Result flags: `--save-result --save-detailed`
- Result directory: the candidate raw-output directory
- Model: match the model passed to `vllm serve`
- Host and port: match the submitted Slurm job server
- Require explicit values for dataset path, prompt count, and maximum concurrency.

## Parameter Groups

- Connection: `host`, `port`, `baseUrl`, `endpoint`, `backend`, `model`.
- Dataset: `datasetName`, `datasetPath`, Hugging Face subset/split, custom dataset flags.
- Workload: `numPrompts`, `requestRate`, `burstiness`, `maxConcurrency`.
- Sampling: `temperature`, `topP`, `topK`, output length controls.
- Output: `resultDir`, `resultFilename`, `saveDetailed`, timeline and dataset plots.

Keep Slurm resources and vLLM server parameters outside the benchmark config. Store DP/TP values as candidate metadata rather than benchmark CLI arguments.

## Validation Rules

- Require `numPrompts > 0`, except datasets that intentionally support `-1` for all samples.
- Require `maxConcurrency > 0` when provided.
- Accept `requestRate = "inf"` or a finite positive number.
- Require `burstiness > 0`; omit it when request rate is infinite because it has no effect.
- Require `0 <= temperature`, `0 <= topP <= 1`, and `topK >= -1` when provided.
- Require a local dataset path for `sharegpt`, `custom`, `custom_audio`, `custom_image`, `spec_bench`, and `speed_bench` unless the selected mode explicitly supports a remote dataset ID.
- Use `datasetName = "hf"` for Hugging Face datasets and keep the dataset ID in `datasetPath` or the documented Hugging Face field.
- Validate backend and endpoint together:
  - Text completions: `vllm` and `/v1/completions`.
  - Chat or multimodal: `openai-chat` and `/v1/chat/completions`.
  - ASR: `openai-audio` and `/v1/audio/transcriptions`.
- Reject unsupported combinations before submitting a Slurm job.

## CLI Mapping

- Omit optional flags that are unset; do not emit empty strings.
- Emit boolean flags only when enabled.
- Keep deterministic argument ordering: command, connection, model, dataset, workload, sampling, output.
- Pass JSON-valued options as one argument without shell interpolation.
- Create a unique result filename per DP/TP candidate.
- Write generated arguments to the run config for debugging and reproducibility.

## Result Contract

Normalize each candidate result to these fields when available:

- `successfulRequests`
- `failedRequests`
- `benchmarkDurationSeconds`
- `requestThroughput`
- `inputTokenCount`
- `outputTokenCount`
- `outputTokenThroughput`
- `totalTokenThroughput`
- `meanTtftMs`, `medianTtftMs`, `p99TtftMs`
- `meanTpotMs`, `medianTpotMs`, `p99TpotMs`
- `meanItlMs`, `medianItlMs`, `p99ItlMs`
- `rawResultPath`

Do not assume every vLLM version emits every metric. Represent unavailable metrics as `null`, retain the raw result, and show parsing warnings in the TUI.

## Comparison Integrity

- Change only DP/TP and explicitly selected server parameters across candidates.
- Keep dataset, prompt selection, seed, sampling, request rate, and concurrency identical.
- Record the vLLM version and complete benchmark arguments.
- Mark failed or partial candidates; never rank them as successful results.
- Rank using the primary metric selected by the product spec, with failures and latency guardrails applied separately.

## Reference Routing

Read [benchmark-methods.md](references/benchmark-methods.md) when implementing:

- Dataset-specific fields or download instructions.
- Custom text, audio, image, or Hugging Face datasets.
- Ramp-up, burstiness, request rate, or concurrency profiles.
- Timeline and dataset-stat plots.
- Offline throughput benchmarks.
- Metrics or flags not covered by this core workflow.

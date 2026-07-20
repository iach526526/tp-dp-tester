# vLLM DP/TP Tester Spec

## Goal
- Build a TypeScript TUI tool to benchmark vLLM `data_parallel_size` and `tensor_parallel_size` combinations.
- Help users find the best DP/TP layout for the current GPU allocation.
- Keep runs repeatable, comparable, and easy to inspect.

## Target Users
- Engineers running vLLM on GPU servers or Slurm clusters.
- Users who want quick DP/TP comparison without manually editing shell scripts.

## Initial Scope
- Generate DP/TP test combinations from user-selected GPU counts.
- Start vLLM with each candidate configuration.
- Wait until the server is ready.
- Run a benchmark request workload.
- Collect results into a readable summary.
- Show progress and results in a TUI.

## Out of Scope
- Fine-tuning or training workloads.
- Full cluster scheduler management beyond launching test commands.
- Automatic model selection.
- Long-running production serving.

## Runtime Environment
- Language: TypeScript.
- Interface: TUI.
- Target server: vLLM OpenAI-compatible API server.
- Expected environment: local GPU host or Slurm job shell.
- Reference launch script: `ref.sh`.

## User Inputs
- Model name or local model path.
- Total GPUs available.
- GPU group sizes to test, initially: `2`, `4`, `8`.
- Candidate DP/TP rules.
- vLLM port.
- Benchmark prompt set.
- Benchmark duration or request count.
- Concurrency levels.
- Output directory.

## DP/TP Combination Rules
- `dp_size * tp_size` must equal the GPU group size.
- Candidate group sizes must not exceed total available GPUs.
- Default candidates:
  - `2 GPUs`: `DP=1 TP=2`, `DP=2 TP=1`
  - `4 GPUs`: `DP=1 TP=4`, `DP=2 TP=2`, `DP=4 TP=1`
  - `8 GPUs`: `DP=1 TP=8`, `DP=2 TP=4`, `DP=4 TP=2`, `DP=8 TP=1`

## Test Flow
- Read user options from the TUI.
- Validate GPU count and candidate combinations.
- For each candidate:
  - Prepare environment variables.
  - Start `vllm serve`.
  - Poll health or model endpoint until ready.
  - Run benchmark workload.
  - Capture metrics.
  - Stop vLLM cleanly.
- Rank candidates by selected primary metric.
- Save raw logs and summarized results.

## Metrics
- Startup time.
- Successful request count.
- Failed request count.
- Requests per second.
- Tokens per second.
- Time to first token.
- End-to-end latency.
- GPU memory usage.
- Error reason, if any.

## TUI Views
- Setup view:
  - Model.
  - GPU count.
  - Group sizes.
  - Benchmark settings.
- Candidate preview:
  - DP/TP matrix.
  - Estimated number of runs.
- Run progress:
  - Current candidate.
  - Server startup status.
  - Benchmark progress.
  - Recent logs.
- Results view:
  - Ranked table.
  - Failed configurations.
  - Best configuration.
  - Output file paths.

## Output Files
- `runs/<timestamp>/config.json`
- `runs/<timestamp>/summary.json`
- `runs/<timestamp>/summary.md`
- `runs/<timestamp>/logs/<candidate>.log`
- `runs/<timestamp>/raw/<candidate>.json`

## Error Handling
- Skip invalid DP/TP combinations.
- Mark startup failures separately from benchmark failures.
- Stop the active vLLM process when a run is interrupted.
- Preserve partial results.
- Show actionable error messages in the TUI.

## Open Questions
- Should the first version run inside an existing Slurm allocation, or should it submit Slurm jobs itself?
- Which benchmark workload should be used first: built-in simple HTTP requests, `vllm bench`, or an external benchmark tool?
- What is the primary ranking metric: tokens per second, latency, cost of failures, or a weighted score?
- Should each GPU group size use all available GPUs, or should tests run on isolated subsets such as only 2 GPUs on an 8-GPU node?
- Should the tool support multi-node DP in the first version?

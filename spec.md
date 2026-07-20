# vLLM DP/TP Tester Spec

## Goal
- Build a TypeScript TUI tool to benchmark vLLM `data_parallel_size` and `tensor_parallel_size` combinations.
- Help users find the best DP/TP layout for the selected Slurm GPU allocation.
- Keep runs repeatable, comparable, and easy to inspect.

## Target Users
- Engineers running vLLM on GPU servers or Slurm clusters.
- Users who want quick DP/TP comparison without manually editing shell scripts.

## Initial Scope
- Generate DP/TP test combinations from user-selected GPU counts.
- Generate Slurm job scripts from a default template.
- Submit benchmark jobs from the TUI.
- Start vLLM with each candidate configuration inside the submitted job.
- Wait until the server is ready.
- Run a benchmark request workload.
- Collect results into raw files and a readable summary.
- Show benchmark results in the TUI after the run completes.

## Out of Scope
- Fine-tuning or training workloads.
- Advanced cluster scheduler management beyond job submission and polling.
- Automatic model selection.
- Long-running production serving.

## Runtime Environment
- Language: TypeScript.
- Interface: TUI.
- Target server: vLLM OpenAI-compatible API server.
- Expected environment: Slurm cluster login node or submit host.
- Job execution: Slurm submitted job.
- Reference launch script: `ref.sh`.

## User Inputs
- Model name or local model path.
- Total GPUs available.
- GPU group sizes to test, initially: `2`, `4`, `8`.
- Candidate DP/TP rules.
- Slurm account.
- Slurm partition.
- Node count.
- CPU count.
- Memory.
- Time limit.
- vLLM port.
- Benchmark prompt set.
- Benchmark duration or request count.
- Concurrency levels.
- Output directory, default: current working directory.

## Default Slurm Template
- The tool ships with a default Slurm template based on `ref.sh`.
- Users can start a benchmark by selecting options in the TUI without editing shell files.
- Template defaults:
  - Job name: `vllm-dp-tp-test`
  - Nodes: `1`
  - Tasks: `1`
  - GPUs: selected GPU group size
  - CPUs per task: `32`
  - Memory: `128G`
  - Time limit: `01:00:00`
  - CUDA module: `cuda/12.6`
  - vLLM working directory: `$HOME/vllm`
  - Python environment: `$HOME/vllm/.venv`
- Template variables:
  - `MODEL`
  - `PORT`
  - `DP_SIZE`
  - `TP_SIZE`
  - `API_SERVER_COUNT`
  - `MAX_NUM_SEQS`
  - `MAX_NUM_BATCHED_TOKENS`
  - `GPU_MEMORY_UTILIZATION`
- The generated job script is saved with the run output.

## DP/TP Combination Rules
- `dp_size * tp_size` must equal the GPU group size.
- Candidate group sizes must not exceed total available GPUs.
- Default candidates:
  - `2 GPUs`: `DP=1 TP=2`, `DP=2 TP=1`
  - `4 GPUs`: `DP=1 TP=4`, `DP=2 TP=2`, `DP=4 TP=1`
  - `8 GPUs`: `DP=1 TP=8`, `DP=2 TP=4`, `DP=4 TP=2`, `DP=8 TP=1`

## Execution Strategy
- Generate one independent Slurm job for each candidate.
- Execute candidates sequentially.
- Submit the next candidate only after the current job reaches a terminal state and its result files are collected.
- Do not submit all candidate jobs in advance.
- Continue to the next candidate after a candidate failure unless the user cancels the run.
- Keep each candidate's job ID, script, logs, and raw benchmark result separate.

## Test Flow
- Read user options from the TUI.
- Ask for output directory, defaulting to the current directory.
- Validate GPU count and candidate combinations.
- Generate one run directory.
- For each candidate:
  - Generate a Slurm script from the default template.
  - Submit the job with `sbatch`.
  - Poll Slurm job status.
  - Inside the job:
    - Prepare environment variables.
    - Start `vllm serve`.
    - Poll health or model endpoint until ready.
    - Run `vllm bench serve` with the shared benchmark configuration.
    - Capture metrics.
    - Stop vLLM cleanly.
  - Wait for the job to reach a terminal state.
  - Load candidate result files.
  - Submit the next candidate.
- Rank candidates by selected primary metric.
- Save raw logs and summarized results.
- Show the benchmark result table in the TUI.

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
  - Slurm account and partition.
  - Slurm resources.
  - Benchmark settings.
  - Output directory.
- Candidate preview:
  - DP/TP matrix.
  - Estimated number of runs.
  - Generated Slurm resource summary.
- Run progress:
  - Current candidate.
  - Submitted Slurm job ID.
  - Slurm job status.
  - Server startup status from logs.
  - Benchmark progress.
  - Recent logs.
- Results view:
  - Ranked table.
  - Per-candidate benchmark metrics.
  - Failed configurations.
  - Best configuration.
  - Output file paths.

## Output Files
- `runs/<timestamp>/config.json`
- `runs/<timestamp>/summary.json`
- `runs/<timestamp>/summary.md`
- `runs/<timestamp>/jobs/<candidate>.sbatch`
- `runs/<timestamp>/logs/<candidate>.log`
- `runs/<timestamp>/raw/<candidate>.json`

## Error Handling
- Skip invalid DP/TP combinations.
- Mark Slurm submission failures separately from runtime failures.
- Mark startup failures separately from benchmark failures.
- Stop the active vLLM process when a run is interrupted.
- Preserve partial results.
- Show actionable error messages in the TUI.

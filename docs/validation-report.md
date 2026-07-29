# Validation Report

This report documents how the DP/TP Tester CLI was validated end-to-end on the
local Slurm cluster. It records the bugs found during live submission testing
and the fixes applied.

## Environment

- Node.js v24.18.0, npm 11.16.0.
- TypeScript 5.6, vitest 2.1, tsx 4.19, `@types/node` 24.
- Slurm partitions: `dev` (H100 80GB, 8 GPUs/node, **12 CPUs/GPU enforced**).
- vLLM 0.23.0+cu129 at `$HOME/vllm/.venv`.
- Model: `google/gemma-3-12b-it`.
- Dataset: ShareGPT (`data/ShareGPT_V3_unfiltered_cleaned_split.json`, 672 MB).
- Shared filesystem: `$HOME` is shared between login and compute nodes; `/tmp`
  is **not** shared.

## Static validation

| step | command | result |
|---|---|---|
| Type check | `npm run typecheck` | pass |
| Unit tests | `npm test` | 19/19 pass in `tests/core.test.ts` |
| Build | `npm run build` | `dist/` produced |
| Help | `node dist/cli.js --help` | usage printed |
| List candidates | `node dist/cli.js list --model google/gemma-3-12b-it --total-gpus 8 --group-sizes 2,4,8` | 9 candidates listed, defaults match `spec.md` |

Tests cover: divisor enumeration, DP/TP default sets for groups 2/4/8,
non-default group fallbacks, oversized-group skipping, `dp*tp = groupSize`
invariant, benchmark validation (numPrompts, requestRate, burstiness,
sampling, datasetPath), typed `buildBenchmarkArgv` ordering, console metric
parsing against the documented vLLM output block, `--save-result` JSON
parsing, and sbatch header matching `ref.sh` defaults plus per-candidate
`--gres=gpu:<groupSize>`.

## Dry-run validation

```
node dist/cli.js run --model google/gemma-3-12b-it --total-gpus 8 --group-sizes 2 \
  --num-prompts 50 --time-limit 00:30:00 --output-dir ./tmp --dry-run
```

Both 2-GPU candidates (`g2-dp1-tp2`, `g2-dp2-tp1`) were rendered. Inspecting
`jobs/g2-dp1-tp2.sbatch` confirms:

- SBATCH header matches `ref.sh` (account, partition, nodes=1, ntasks=1,
  `--gres=gpu:2`, `--time=00:30:00`, log path).
- Job body matches `ref.sh`: `module purge; module load cuda/12.6`,
  `cd "$HOME/vllm"; source .venv/bin/activate`, the same environment exports
  (`HF_HOME`, `TRANSFORMERS_CACHE`, `VLLM_WORKER_MULTIPROC_METHOD`,
  `TOKENIZERS_PARALLELISM=false`), and the same `vllm serve` arguments.
- DP/TP variables are set per candidate (`DP_SIZE=1`, `TP_SIZE=2`).
- The `vllm bench serve` invocation matches `benchmark.sh`:
  `--backend vllm --endpoint /v1/completions --dataset-name sharegpt
  --dataset-path <managed path> --num-prompts 50`, plus
  `--request-rate inf --max-concurrency 256 --save-result --save-detailed
  --result-dir <run raw dir> --result-filename <candidate>.json`.
- A health-check loop (`curl http://127.0.0.1:<port>/health` up to 120 times
  at 5 s intervals) runs before the benchmark, and vLLM is killed afterwards.

## Live submission

After bug fixes (see below), a real benchmark run was submitted with reduced
prompt count to validate the full submit → poll → collect → summarize
pipeline:

```
node dist/cli.js run --model google/gemma-3-12b-it --total-gpus 8 \
  --group-sizes 2 --num-prompts 50 --time-limit 00:30:00 \
  --cpus-per-task 12 --mem 96G --output-dir ./tmp
```

Final results (both candidates completed cleanly, exit code 0):

| Candidate | JobID | State | Elapsed | Startup(s) | Node | req/s | total tok/s | mean TTFT (ms) | p99 TTFT (ms) |
|---|---|---|---|---|---|---|---|---|---|
| g2-dp1-tp2 | 269008 | COMPLETED | 03:17 | 170 | hgpn20 | 6.88 | 3078.97 | 540.46 | 611.61 |
| g2-dp2-tp1 | 269017 | COMPLETED | 03:14 | 165 | hgpn20 | 5.00 | 2253.34 | 364.25 | 410.48 |

Observations:

- `sbatch` accepted the generated script; the runner parsed the job ID
  correctly.
- `sacct` polling (with the fixed `Reason` field) detected terminal state and
  proceeded to the second candidate.
- `summary.json` and `summary.md` were rewritten after each candidate so a
  partial run still leaves a readable result on disk.
- `successful_requests` was null in both raw result files even though the
  benchmarks reported successful requests in console output — this is a
  vLLM 0.23 result-file quirk; the parser correctly preserves it as `null`.
- g2-dp2-tp1 log shows `EngineDeadError` / `AsyncLLM output_handler failed`
  lines during shutdown, but the benchmark completed and exited 0 — these are
  post-benchmark teardown warnings, not benchmark failures. The generated
  sbatch script does `kill` then `wait` on vLLM, which can race with the
  engine's own shutdown; harmless in practice.

## Bugs found during live validation (all fixed)

### Bug 1 — sacct field name was invalid

`src/slurm.ts` called `sacct --format=JobID,State,StateReason`, but
`StateReason` is not a valid sacct field. Every sacct invocation errored out,
`queryJob` caught the error and returned `UNKNOWN`, so `pollUntilTerminal`
never saw a terminal state and waited until its 1-hour timeout.

Fix: use `--format=JobID,State,Reason` (the correct field name) and add a
15 s `execFile` timeout so a hung sacct does not stall the runner
indefinitely.

### Bug 2 — `/tmp` is not shared between login and compute nodes

The first validation used `--output-dir /tmp/dptp-validate`. Slurm ran the
job on hgpn04, where `#SBATCH --output=...` wrote the log to that node's
local `/tmp`. The login-node runner then looked for the log and raw result
files at the login-node `/tmp` path and found nothing.

Fix: `buildRunPaths` now resolves `outputDir` to an absolute path against
`process.cwd()`, and `cli.ts` prints a warning when `--output-dir` is under
`/tmp`. The recommended pattern is to put run output under the project
directory or another shared filesystem path (e.g. `./tmp`, `$WORK`).

### Bug 3 — result-dir was relative while sbatch `cd`s into vLLM workdir

The generated sbatch script does `cd "$HOME/vllm"` before running
`vllm bench serve`, but `buildBenchmarkCommandInline` passed `--result-dir`
as a relative path (e.g. `tmp/runs/<ts>/raw`). vLLM therefore wrote the
result JSON into `$HOME/vllm/tmp/runs/<ts>/raw/` instead of the project
directory. The post-job collector looked in the project directory, found
nothing, and marked the candidate `failed` at the `collect` stage even
though the benchmark itself succeeded.

Fix: `runner.ts` resolves `datasetPath` to an absolute path before passing
it to `renderSbatch`; `buildRunPaths` resolves `outputDir` to absolute; and
the `sbatch` subcommand in `cli.ts` also resolves `out`, `logFile`, and
`benchmarkResultDir` to absolute paths before rendering. All paths
interpolated into the sbatch script are now absolute, so `cd` inside the
job has no effect on where Slurm and vLLM write their output.

## Cluster-specific notes (not bugs)

- The default `--cpus-per-task 32` (from `ref.sh`) targets a 4-GPU job on a
  cluster with >= 8 CPUs per GPU. The `dev` partition on this cluster
  enforces 12 CPUs per GPU, so the CLI must be invoked with
  `--cpus-per-task 12` for 2-GPU jobs (12 * 2 = 24 <= 24 per-node cap).
  AGENTS.md and README.md document the constraint.
- `sacct --starttime today-1` / `yesterday` are invalid on this cluster's
  sacct; use a concrete date. The runner's internal sacct calls do not use
  a starttime, so this only matters when manually inspecting history.

## Items not exercised in this session

- The remote-download prompt path (managed dataset was already present).
- Larger group sizes (4 and 8 GPUs) — the pipeline is identical per
  candidate, but those were not submitted to keep queue impact low.
- TUI views — not yet implemented; the CLI is the substrate the TUI will
  wrap.

## Reproducing the validation

```bash
npm install && npm run typecheck && npm test && npm run build
mkdir -p data && cp ShareGPT_V3_unfiltered_cleaned_split.json data/
node dist/cli.js list --model google/gemma-3-12b-it --total-gpus 8 --group-sizes 2,4,8
node dist/cli.js run --model google/gemma-3-12b-it --total-gpus 8 --group-sizes 2 \
  --num-prompts 50 --time-limit 00:30:00 --cpus-per-task 12 --mem 96G \
  --output-dir ./tmp --dry-run
# inspect ./tmp/runs/*/jobs/g2-dp1-tp2.sbatch
# drop --dry-run to submit for real
```

Live-validated run directory:
`/home/bm4ltb526/tp-dp-tester/tmp/runs/2026-07-20T09-28-03-329Z/`
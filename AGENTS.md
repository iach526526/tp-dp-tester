# AGENTS.md — DP/TP Tester

Guidance for AI agents (and humans) working on this repository.

## Project

A TypeScript CLI/TUI tool for benchmarking vLLM `data_parallel_size` (DP) and
`tensor_parallel_size` (TP) combinations on a Slurm cluster. See `spec.md` for
the product spec, `ref.sh` for the reference vLLM launch script, and
`benchmark.sh` for the reference benchmark invocation. The
`.agents/skills/vllm-benchmark-parameters/` skill documents how to map options
to `vllm bench serve` and how to parse results.

## Layout

```
.
├── src/                TypeScript source
│   ├── cli.ts          CLI entry point (argv parsing, subcommands)
│   ├── config.ts       Types + defaults for RunConfig / Candidate / BenchmarkSettings
│   ├── candidates.ts   DP/TP candidate generation and validation
│   ├── sbatch.ts       Slurm job script rendering (based on ref.sh)
│   ├── benchmark.ts    vllm bench serve argv builder + result/console parsers
│   ├── slurm.ts        sbatch submit + sacct polling + scancel
│   ├── dataset.ts      Dataset path validation + managed download
│   └── runner.ts       Orchestrates a run: per-candidate submit/poll/collect
├── tests/              vitest unit tests
├── data/               Managed datasets (created at install/runtime)
├── dist/               Compiled JS output (gitignored)
├── runs/               Benchmark run output (gitignored, written to --output-dir)
├── spec.md             Working product spec
├── ref.sh              Reference vLLM DP launch script (Slurm)
├── benchmark.sh        Reference vllm bench serve invocation
└── benchmarkMethod.md  vLLM benchmark documentation reference
```

## Required tools

- Node.js >= 20 (validated on v24.18.0)
- npm
- Slurm client commands on PATH: `sbatch`, `sacct`, `scancel`, `squeue`,
  `sinfo`. The runner calls these directly.
- A working vLLM installation reachable from the Slurm compute nodes (default
  `$HOME/vllm/.venv`). vLLM 0.23+ is assumed for `vllm bench serve`.

## Common commands

```bash
npm install            # install dev deps
npm run typecheck      # tsc --noEmit
npm test               # vitest run (unit tests)
npm run test:watch     # vitest in watch mode
npm run build          # compile to dist/
npm run dev <args>     # run via tsx without compiling
npm start -- <args>    # run the compiled CLI (same as: node dist/cli.js <args>)
```

Always run `npm run typecheck` and `npm test` before considering a change
complete. Do not introduce new runtime dependencies without a strong reason;
the CLI is intentionally dependency-light (Node built-ins only).

## CLI usage

```bash
# List DP/TP candidates without submitting anything
node dist/cli.js list --model google/gemma-3-12b-it --total-gpus 8 --group-sizes 2,4,8

# Generate sbatch scripts for inspection, no submission
node dist/cli.js run --model <model> --total-gpus 8 --group-sizes 2 \
  --num-prompts 50 --output-dir /tmp/out --dry-run

# Submit real benchmark jobs sequentially
node dist/cli.js run --model <model> --total-gpus 8 --group-sizes 2 \
  --num-prompts 50 --cpus-per-task 12 --mem 96G --output-dir /tmp/out

# Render a single candidate's sbatch from a JSON config
node dist/cli.js sbatch --config my.json --candidate g4-dp2-tp2 --out /tmp/x.sbatch

# Validate a JSON config and list its candidates
node dist/cli.js validate-config --config my.json
```

## Run output layout

For each run, the runner creates `runs/<timestamp>/` under `--output-dir`
(spec section "Output Files"):

- `config.json` — frozen config + candidate list
- `summary.json` — machine-readable per-candidate result summary
- `summary.md` — human-readable result table
- `jobs/<candidate>.sbatch` — the exact script submitted to Slurm
- `logs/<candidate>.log` — Slurm stdout+stderr
- `raw/<candidate>.json` — `vllm bench serve` `--save-result` output

## Configuration rules to respect

- `dp_size * tp_size` must equal the selected GPU group size.
- Group sizes must not exceed `--total-gpus`; the generator silently skips
  oversized groups.
- `numPrompts` must be a positive integer (or `-1` for datasets that allow it).
- `maxConcurrency` must be a positive integer.
- `requestRate` is `"inf"` or a finite positive number.
- `burstiness` is only emitted when `requestRate` is finite (per vLLM docs).
- `datasetPath` is required for `sharegpt`, `custom`, `custom_audio`,
  `custom_image`, `spec_bench`, `speed_bench`, and `sonnet`.
- Backend/endpoint pairs are validated together; the CLI defaults to
  `vllm` + `/v1/completions` for text completions.

## Slurm cluster notes

- The default `--cpus-per-task 32` (from `ref.sh`) assumes a 4-GPU job on a
  cluster with >= 8 CPUs per GPU. On clusters that enforce a CPU-per-GPU
  ratio (this dev partition enforces 12 CPUs/GPU), pass
  `--cpus-per-task 12` (or `cpus-per-task * group-size <= per-node CPU cap`).
- The generated sbatch script polls `http://127.0.0.1:<port>/health` up to
  120 times at 5 s intervals (10 min) before giving up, then runs
  `vllm bench serve`, then kills vLLM and exits with the benchmark's exit code.

## Adding a new benchmark option

1. Add the field to `BenchmarkSettings` (or `VllmServerSettings`) in
   `src/config.ts` with a sensible default.
2. Emit it in `buildBenchmarkArgv` (or `renderSbatch`) only when set; never
   emit empty strings.
3. Add a validator to `validateBenchmarkSettings`.
4. Expose it in the CLI argv parsing in `src/cli.ts`.
5. Map any new result-file key in `RESULT_FILE_KEYS` / `NUMERIC_METRIC_KEYS`.
6. Add a test in `tests/core.test.ts`.
7. Run `npm run typecheck && npm test`.

## Do not

- Do not shell-concatenate user input into a command string. Always build
  typed argv arrays (`buildBenchmarkArgv`) and use `execFile`. The generated
  sbatch script does interpolate shell variables for the in-job commands,
  which is expected because it runs inside the Slurm job.
- Do not submit all candidate jobs at once; the runner submits them
  sequentially (spec "Execution Strategy").
- Do not download datasets without explicit user confirmation
  (`resolveDatasetPath` in `src/cli.ts`).
- Do not commit `runs/`, `dist/`, or `node_modules/`.
- Do not add comments to source files unless asked.

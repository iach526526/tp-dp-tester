# DP.TP Tester

A TypeScript TUI tool for testing vLLM `data_parallel_size` and `tensor_parallel_size` combinations.

## Purpose
- Automatically run DP/TP benchmark candidates.
- Compare throughput, latency, startup behavior, and failures.
- Help identify the best vLLM serving layout for the current GPU allocation.

## Planned Flow
- Install the launcher and managed datasets in one dedicated directory.
- Open the TypeScript TUI.
- Select model, GPU groups, Slurm resources, and benchmark settings.
- Confirm automatic download when a selected dataset is missing.
- Choose an output directory, defaulting to the current directory.
- Submit generated Slurm jobs from the TUI.
- View the benchmark result table directly in the TUI.

## Current Status
- Planning stage.
- See `spec.md` for the working product spec.
- See `ref.sh` for the current reference vLLM launch script.

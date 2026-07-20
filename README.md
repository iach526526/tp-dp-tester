# DP.TP Tester

A TypeScript TUI tool for testing vLLM `data_parallel_size` and `tensor_parallel_size` combinations.

## Purpose
- Automatically run DP/TP benchmark candidates.
- Compare throughput, latency, startup behavior, and failures.
- Help identify the best vLLM serving layout for the current GPU allocation.

## Current Status
- Planning stage.
- See `spec.md` for the working product spec.
- See `ref.sh` for the current reference vLLM launch script.

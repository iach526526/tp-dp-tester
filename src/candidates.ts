import type { Candidate, RunConfig } from "./config.js";

const DEFAULT_CANDIDATES: Record<number, Array<[number, number]>> = {
  2: [[1, 2], [2, 1]],
  4: [[1, 4], [2, 2], [4, 1]],
  8: [[1, 8], [2, 4], [4, 2], [8, 1]],
};

export function divisorsOf(n: number): number[] {
  const out: number[] = [];
  for (let i = 1; i <= n; i++) {
    if (n % i === 0) out.push(i);
  }
  return out;
}

export function candidatesForGroupSize(groupSize: number): Array<[number, number]> {
  const defaults = DEFAULT_CANDIDATES[groupSize];
  if (defaults) return defaults;
  const out: Array<[number, number]> = [];
  for (const dp of divisorsOf(groupSize)) {
    out.push([dp, groupSize / dp]);
  }
  return out;
}

export function generateCandidates(config: RunConfig): Candidate[] {
  const candidates: Candidate[] = [];
  for (const groupSize of config.groupSizes) {
    if (groupSize > config.totalGpus) {
      continue;
    }
    for (const [dp, tp] of candidatesForGroupSize(groupSize)) {
      candidates.push({
        groupSize,
        dpSize: dp,
        tpSize: tp,
        name: `g${groupSize}-dp${dp}-tp${tp}`,
      });
    }
  }
  return candidates;
}

export function validateCandidates(config: RunConfig, candidates: Candidate[]): string[] {
  const errors: string[] = [];
  if (candidates.length === 0) {
    errors.push("No valid DP/TP candidates generated for the selected group sizes.");
  }
  for (const c of candidates) {
    if (c.dpSize * c.tpSize !== c.groupSize) {
      errors.push(`Candidate ${c.name}: dp*tp != groupSize.`);
    }
    if (c.groupSize > config.totalGpus) {
      errors.push(`Candidate ${c.name}: group size exceeds total GPUs.`);
    }
  }
  return errors;
}

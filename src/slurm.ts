import { execFile } from "node:child_process";
import { promisify } from "node:util";

const pexecFile = promisify(execFile);

export interface SubmitResult {
  jobId: string;
  stdout: string;
  stderr: string;
}

export async function submitSbatch(scriptPath: string, extraArgs: string[] = []): Promise<SubmitResult> {
  const { stdout, stderr } = await pexecFile("sbatch", [...extraArgs, scriptPath]);
  const match = stdout.match(/Submitted batch job (\d+)/);
  if (!match || !match[1]) {
    throw new Error(`Unable to parse sbatch output: ${stdout.trim()}`);
  }
  return { jobId: match[1], stdout, stderr };
}

export type SlurmJobState =
  | "PENDING"
  | "RUNNING"
  | "COMPLETED"
  | "FAILED"
  | "CANCELLED"
  | "TIMEOUT"
  | "NODE_FAIL"
  | "OUT_OF_MEMORY"
  | "BOOT_FAIL"
  | "UNKNOWN";

export interface JobInfo {
  jobId: string;
  state: SlurmJobState;
  stateReason?: string;
}

export async function queryJob(jobId: string): Promise<JobInfo> {
  try {
    const { stdout } = await pexecFile("sacct", [
      "-j",
      jobId,
      "--noheader",
      "--format=JobID,State,Reason",
      "--parsable2",
    ], { timeout: 15000 });
    const lines = stdout.split(/\r?\n/).filter((l) => l.trim());
    for (const line of lines) {
      const [id, state, reason] = line.split("|");
      if (id === jobId) {
        return { jobId, state: normalizeState(state ?? ""), stateReason: reason ?? "" };
      }
    }
    return { jobId, state: "UNKNOWN" };
  } catch (err) {
    return { jobId, state: "UNKNOWN" };
  }
}

function normalizeState(s: string): SlurmJobState {
  const upper = (s ?? "").toUpperCase().trim();
  const known: SlurmJobState[] = [
    "PENDING",
    "RUNNING",
    "COMPLETED",
    "FAILED",
    "CANCELLED",
    "TIMEOUT",
    "NODE_FAIL",
    "OUT_OF_MEMORY",
    "BOOT_FAIL",
  ];
  if (known.includes(upper as SlurmJobState)) return upper as SlurmJobState;
  return "UNKNOWN";
}

export function isTerminal(state: SlurmJobState): boolean {
  return (
    state === "COMPLETED" ||
    state === "FAILED" ||
    state === "CANCELLED" ||
    state === "TIMEOUT" ||
    state === "NODE_FAIL" ||
    state === "OUT_OF_MEMORY" ||
    state === "BOOT_FAIL"
  );
}

export function isSuccess(state: SlurmJobState): boolean {
  return state === "COMPLETED";
}

export async function cancelJob(jobId: string): Promise<void> {
  try {
    await pexecFile("scancel", [jobId]);
  } catch {
    // ignore
  }
}

export async function pollUntilTerminal(
  jobId: string,
  opts: { intervalSec?: number; timeoutSec?: number } = {},
): Promise<JobInfo> {
  const interval = (opts.intervalSec ?? 15) * 1000;
  const timeout = (opts.timeoutSec ?? 3600) * 1000;
  const start = Date.now();
  let info: JobInfo = await queryJob(jobId);
  while (!isTerminal(info.state)) {
    if (Date.now() - start > timeout) {
      await cancelJob(jobId);
      throw new Error(`Job ${jobId} timed out after ${opts.timeoutSec ?? 3600}s`);
    }
    await sleep(interval);
    info = await queryJob(jobId);
  }
  return info;
}

function sleep(ms: number): Promise<void> {
  return new Promise((r) => setTimeout(r, ms));
}

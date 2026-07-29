import { createWriteStream, existsSync, statSync } from "node:fs";
import { mkdir, rename, stat } from "node:fs/promises";
import { dirname, join } from "node:path";
import { Readable } from "node:stream";
import { pipeline } from "node:stream/promises";

export interface DatasetValidation {
  ok: boolean;
  reason?: string;
  path: string;
  sizeBytes?: number;
}

export function validateDatasetFile(path: string): DatasetValidation {
  if (!path) return { ok: false, reason: "Dataset path is empty.", path };
  if (!existsSync(path)) return { ok: false, reason: `Dataset not found at ${path}`, path };
  try {
    const st = statSync(path);
    if (!st.isFile()) return { ok: false, reason: `${path} is not a file.`, path };
    if (st.size === 0) return { ok: false, reason: `${path} is empty.`, path };
    if (!st.mode && 0o400) {
      // best-effort readability check
    }
    return { ok: true, path, sizeBytes: st.size };
  } catch (err) {
    return { ok: false, reason: `Cannot stat ${path}: ${(err as Error).message}`, path };
  }
}

export async function downloadDataset(url: string, destPath: string): Promise<DatasetValidation> {
  await mkdir(dirname(destPath), { recursive: true });
  const partial = `${destPath}.part`;
  const res = await fetch(url);
  if (!res.ok || !res.body) {
    return { ok: false, reason: `Download failed: HTTP ${res.status} ${res.statusText}`, path: destPath };
  }
  const ws = createWriteStream(partial);
  await pipeline(Readable.fromWeb(res.body as unknown as import("stream/web").ReadableStream), ws);
  await rename(partial, destPath);
  return validateDatasetFile(destPath);
}

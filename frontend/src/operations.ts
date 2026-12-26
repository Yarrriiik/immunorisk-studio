import type { Input } from "./contracts";

export type PendingOperation = {
  key: string;
  owner: string;
  kind: "analysis" | "scenario";
  cohort: Input["cohort"];
  inputHash?: string;
  parentId?: string;
  previewId?: string;
  draftId?: string;
  createdAt: string;
};
const prefix = "immunorisk-operation:v1:";

export async function inputDigest(input: Input) {
  const bytes = new TextEncoder().encode(
    JSON.stringify({
      cohort: input.cohort,
      ...(input.model_mode && input.model_mode !== "original" ? { model_mode: input.model_mode } : {}),
      ...(input.shared_only ? { shared_only: true } : {}),
      case_id: input.case_id,
      contract_hash: input.contract_hash,
      revision: input.revision,
      reference: { sofa: input.reference.sofa ?? null },
      values: Object.fromEntries(
        Object.entries(input.values).sort(([a], [b]) =>
          a < b ? -1 : a > b ? 1 : 0,
        ),
      ),
    }),
  );
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  return Array.from(new Uint8Array(digest), (byte) =>
    byte.toString(16).padStart(2, "0"),
  ).join("");
}

export function rememberOperation(entry: PendingOperation) {
  // Only routing identifiers and a one-way input digest; never store feature values.
  localStorage.setItem(prefix + entry.key, JSON.stringify(entry));
}
export function forgetOperation(key: string) {
  localStorage.removeItem(prefix + key);
}
export function pendingOperations(owner: string): PendingOperation[] {
  const entries: PendingOperation[] = [];
  for (let index = 0; index < localStorage.length; index++) {
    const key = localStorage.key(index);
    if (!key?.startsWith(prefix)) continue;
    try {
      const entry = JSON.parse(
        localStorage.getItem(key) ?? "null",
      ) as PendingOperation;
      if (
        entry?.owner !== owner ||
        !/^[a-f0-9-]{36}$/.test(entry.key) ||
        key !== prefix + entry.key ||
        !["analysis", "scenario"].includes(entry.kind) ||
        !["sepsis", "peritonitis", "ihd", "il2_postcovid"].includes(
          entry.cohort,
        ) ||
        !Number.isFinite(Date.parse(entry.createdAt)) ||
        (entry.draftId !== undefined &&
          !/^[a-f0-9]{32}$/.test(entry.draftId)) ||
        (entry.kind === "analysis" &&
          !/^[a-f0-9]{64}$/.test(entry.inputHash ?? "")) ||
        (entry.kind === "scenario" &&
          (!/^[a-f0-9]{32}$/.test(entry.parentId ?? "") ||
            !/^[a-f0-9]{32}$/.test(entry.previewId ?? "")))
      )
        continue;
      entries.push(entry);
    } catch {
      /* Ignore unrelated or damaged browser metadata. */
    }
  }
  return entries.sort((a, b) => a.createdAt.localeCompare(b.createdAt));
}
export function operationUrl(entry: PendingOperation, retry = false) {
  const query = new URLSearchParams({ kind: entry.kind });
  if (entry.parentId) query.set("parent_id", entry.parentId);
  return `/operations/${entry.key}${retry ? "/retry" : ""}?${query}`;
}

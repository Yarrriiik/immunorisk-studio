import type { Session, Error as WireError } from "./contracts";
export class ApiError extends Error {
  constructor(
    public status: number,
    public detail: WireError,
  ) {
    super(detail.message);
  }
}
let csrf = "";
export function useSession(session: Session | null) {
  csrf = session?.csrf_token ?? "";
}
export async function api<T>(
  path: string,
  options: RequestInit = {},
): Promise<T> {
  const headers = new Headers(options.headers);
  if (options.body && !(options.body instanceof FormData))
    headers.set("Content-Type", "application/json");
  if (options.method && options.method !== "GET")
    headers.set("X-CSRF-Token", csrf);
  const response = await fetch("/api/v1" + path, {
    ...options,
    headers,
    credentials: "same-origin",
  });
  if (!response.ok) {
    const detail = await response
      .json()
      .catch(() => ({
        code: "network_error",
        message: "Сервер недоступен. Повторите запрос.",
        request_id: "",
        issues: [],
      }));
    throw new ApiError(response.status, detail);
  }
  return response.status === 204 ? (undefined as T) : response.json();
}
export const post = <T>(path: string, data?: unknown, key?: string) =>
  api<T>(path, {
    method: "POST",
    body: data === undefined ? undefined : JSON.stringify(data),
    headers: key ? { "Idempotency-Key": key } : undefined,
  });

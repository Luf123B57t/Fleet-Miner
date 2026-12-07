export class ApiClientError extends Error {
  constructor(
    message: string,
    public readonly status?: number,
  ) {
    super(message);
    this.name = "ApiClientError";
  }
}

const apiBaseUrl = import.meta.env.VITE_API_BASE_URL ?? "";

export type DemoRole = "engineer" | "reviewer";
export const DEMO_ROLE_STORAGE_KEY = "fleet-miner:demo-role";

export function currentDemoRole(): DemoRole {
  try { return window.sessionStorage.getItem(DEMO_ROLE_STORAGE_KEY) === "reviewer" ? "reviewer" : "engineer"; }
  catch { return "engineer"; }
}

export function actorHeaders(): Record<string, string> {
  return currentDemoRole() === "reviewer"
    ? { "X-Actor-Id": "react-demo-reviewer", "X-Actor-Role": "LABELING_MANAGER" }
    : { "X-Actor-Id": "react-demo-engineer", "X-Actor-Role": "PERCEPTION_ENGINEER" };
}

function userMessage(status: number, payload: unknown): string {
  const detail = typeof payload === "object" && payload !== null && "detail" in payload
    ? (payload as { detail?: unknown }).detail
    : undefined;
  const message = typeof payload === "object" && payload !== null && "message" in payload ? (payload as { message?: unknown }).message : undefined;
  if (typeof detail === "string") return detail;
  if (typeof message === "string") return message;
  if (Array.isArray(detail)) return detail.map((item) => typeof item === "object" && item !== null && "msg" in item ? String((item as { msg: unknown }).msg) : "Giá trị không hợp lệ.").join(" ");
  if (status === 404) return "Không tìm thấy dữ liệu được yêu cầu.";
  if (status === 409) return "Yêu cầu xung đột với trạng thái hiện tại. Hãy làm mới và thử lại.";
  if (status === 422) return "Hãy kiểm tra lại cấu hình hoặc dữ liệu đã nhập.";
  if (status === 403) return "Vai trò hiện tại không được phép thực hiện thao tác này.";
  if (status >= 500) return "Backend gặp lỗi nội bộ. Hãy xem log FastAPI hoặc thử lại.";
  return "Backend từ chối yêu cầu này.";
}

export async function request<T>(path: string, options: RequestInit = {}): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${apiBaseUrl}${path}`, {
      ...options,
      headers: { Accept: "application/json", ...actorHeaders(), ...options.headers },
    });
  } catch (error) {
    if (error instanceof Error && error.name === "AbortError") throw error;
    throw new ApiClientError("Cannot reach Fleet Miner. Confirm that the API is running.");
  }
  if (response.ok) return response.status === 204 ? undefined as T : response.json() as Promise<T>;
  let payload: unknown;
  try { payload = await response.json(); } catch { payload = undefined; }
  throw new ApiClientError(userMessage(response.status, payload), response.status);
}

export async function requestBlob(path: string, options: RequestInit = {}): Promise<Blob> {
  let response: Response;
  try {
    response = await fetch(`${apiBaseUrl}${path}`, {
      ...options,
      headers: { Accept: "image/*", ...actorHeaders(), ...options.headers },
    });
  } catch (error) {
    if (error instanceof Error && error.name === "AbortError") throw error;
    throw new ApiClientError("Không thể kết nối Fleet Miner. Hãy kiểm tra FastAPI đang chạy.");
  }
  if (response.ok) return response.blob();
  let payload: unknown;
  try { payload = await response.json(); } catch { payload = undefined; }
  throw new ApiClientError(userMessage(response.status, payload), response.status);
}

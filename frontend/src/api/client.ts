import type {
  AttachmentMetadata,
  BudgetSpec,
  EvaluationEntry,
  Mode,
  PolicyEntry,
  ReadinessResponse,
  RunEvent,
  RunRecord,
} from "../types/neuroroute";

async function jsonFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(url, init);
  if (!resp.ok) {
    let detail = `HTTP ${resp.status}`;
    try {
      const body = await resp.json();
      if (body && typeof body.detail === "string") {
        detail = body.detail;
      }
    } catch {
      // ignore non-JSON error body
    }
    throw new Error(detail);
  }
  return resp.json() as Promise<T>;
}

export function fetchReadiness(): Promise<ReadinessResponse> {
  return jsonFetch("/api/readiness");
}

export function uploadAttachment(file: File): Promise<AttachmentMetadata> {
  const form = new FormData();
  form.append("file", file);
  return jsonFetch("/api/attachments", { method: "POST", body: form });
}

export function createRun(payload: {
  prompt: string;
  attachment_ids: string[];
  collection_id: string | null;
  web_search?: boolean | null;
  mode: Mode;
  budget: BudgetSpec;
}): Promise<{ run_id: string; status: string; policy_version: string }> {
  return jsonFetch("/api/runs", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function fetchRun(runId: string): Promise<RunRecord> {
  return jsonFetch(`/api/runs/${encodeURIComponent(runId)}`);
}

export function cancelRun(runId: string): Promise<{ run_id: string; status: string }> {
  return jsonFetch(`/api/runs/${encodeURIComponent(runId)}/cancel`, { method: "POST" });
}

export function fetchHistory(limit = 25, offset = 0): Promise<{ items: RunRecord[]; total: number }> {
  return jsonFetch(`/api/history?limit=${limit}&offset=${offset}`);
}

export function fetchPolicies(): Promise<{ policies: PolicyEntry[]; evaluations: EvaluationEntry[] }> {
  return jsonFetch("/api/policies");
}

export function activatePolicy(policyId: string): Promise<{ activated: string }> {
  return jsonFetch(`/api/policies/${encodeURIComponent(policyId)}/activate`, {
    method: "POST",
  });
}

export function subscribeRunEvents(
  runId: string,
  afterSequence: number,
  onEvent: (event: RunEvent) => void,
  onError: (err: Event) => void
): EventSource {
  const es = new EventSource(
    `/api/runs/${encodeURIComponent(runId)}/events?after_sequence=${afterSequence}`
  );
  const eventTypes = [
    "run.created",
    "routing.completed",
    "plan.created",
    "node.started",
    "node.completed",
    "node.failed",
    "check.completed",
    "plan.revised",
    "budget.updated",
    "run.finished",
  ];
  for (const et of eventTypes) {
    es.addEventListener(et, (msg) => {
      try {
        const parsed = JSON.parse((msg as MessageEvent).data) as RunEvent;
        onEvent(parsed);
      } catch {
        // ignore malformed event payload
      }
    });
  }
  es.onerror = onError;
  return es;
}

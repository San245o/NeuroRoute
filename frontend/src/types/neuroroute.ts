export type Mode = "fast" | "balanced" | "careful";

export type RunStatus =
  | "running"
  | "completed"
  | "unresolved"
  | "budget_exhausted"
  | "failed"
  | "cancelled";

export interface BudgetSpec {
  max_model_calls: number;
  max_output_tokens_total: number;
  deadline_seconds: number;
  max_estimated_usd?: number | null;
}

export interface AttachmentMetadata {
  id: string;
  filename: string;
  mime_type: string;
  modality: "image" | "audio" | "document" | "unknown";
  size_bytes: number;
  sha256: string;
  decodable: boolean;
}

export interface RouteDecision {
  model_role: "fast" | "strong";
  retrieval: "none" | "single" | "iterative";
  calculator: boolean;
  web_search?: boolean;
  image_processing: boolean;
  audio_processing: boolean;
  verification: "checks" | "checks_and_model";
  needs_review: boolean;
  routing_details: Record<string, unknown>;
  explanation: string;
}

export interface PlanNode {
  id: string;
  component: string;
  depends_on: string[];
  parameters: Record<string, unknown>;
}

export interface ExecutionPlan {
  version: number;
  nodes: PlanNode[];
  revision_reason?: string | null;
}

export interface Usage {
  input_tokens: number | null;
  output_tokens: number | null;
  elapsed_ms: number;
  estimated_usd: number | null;
  pricing_version: string | null;
}

export interface BudgetSnapshot {
  model_calls_used: number;
  model_calls_reserved: number;
  model_calls_limit: number;
  output_tokens_used: number;
  output_tokens_reserved: number;
  output_tokens_limit: number;
  input_tokens_total: number | null;
  estimated_usd_total: number | null;
  estimated_usd_limit: number | null;
  elapsed_seconds: number;
  deadline_seconds: number;
}

export interface EvidenceItem {
  evidence_id: string;
  source_type: string;
  text: string;
  document_id?: string | null;
  chunk_id?: string | null;
  source_location?: string | null;
  document_version?: string | null;
  score?: number | null;
  attachment_id?: string | null;
  metadata?: Record<string, unknown>;
}

export interface CheckResult {
  name: string;
  outcome: "pass" | "fail" | "unknown";
  detail: string;
  evidence_ids: string[];
}

export interface NodeExecutionRecord {
  node_id: string;
  component: string;
  status: "completed" | "failed" | "skipped";
  started_at: string;
  finished_at: string;
  usage: Usage;
  provider?: string | null;
  model?: string | null;
  output_summary: Record<string, unknown>;
  error?: string | null;
}

export interface RunResult {
  run_id: string;
  status: RunStatus;
  answer: string | null;
  checks: CheckResult[];
  evidence: EvidenceItem[];
  decision: RouteDecision | null;
  plans: ExecutionPlan[];
  node_records: NodeExecutionRecord[];
  usage: Usage | null;
  budget: BudgetSnapshot | null;
  policy_version: string;
  escalation_count: number;
  error?: string | null;
}

export interface RunRecord {
  id: string;
  created_at: string;
  status: RunStatus;
  policy_version: string;
  configuration: Record<string, unknown>;
  result: RunResult | null;
}

export interface RunEvent {
  run_id: string;
  sequence: number;
  type: string;
  node_id?: string | null;
  timestamp_utc: string;
  data: Record<string, unknown>;
}

export interface ReadinessResponse {
  laya: {
    status: "uninitialized" | "initializing" | "ready" | "error";
    backend: string;
    checkpoint: string | null;
    loaded_model_id: string | null;
    device: string | null;
    calibrated: boolean;
    load_seconds: number | null;
    error: string | null;
  };
  providers: {
    roles: Record<string, { configured: boolean; provider: string | null; model: string | null }>;
    tavily?: { configured: boolean; has_api_key?: boolean; missing?: string[] };
    [key: string]: unknown;
  };
  active_policy: string | null;
  collections: string[];
}

export interface PolicyEntry {
  id: string;
  created_at: string;
  artifact_path: string;
  manifest: Record<string, unknown>;
  is_active: boolean;
}

export interface EvaluationEntry {
  id: string;
  policy_id: string | null;
  dataset_version: string;
  metrics: Record<string, unknown>;
  created_at: string;
}

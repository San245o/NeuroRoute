import type {
  CheckResult,
  EvidenceItem,
  Mode,
  RouteDecision,
  RunRecord,
} from "../types/neuroroute";

export interface DemoPreset {
  id: string;
  title: string;
  tag: string;
  tierHint: "fast" | "tools" | "docs" | "strong";
  mode: Mode;
  useCollection: boolean;
  prompt: string;
}

export const DEMO_PRESETS: DemoPreset[] = [
  {
    id: "quick-fact",
    title: "Quick Question",
    tag: "Fast model · No tools",
    tierHint: "fast",
    mode: "balanced",
    useCollection: false,
    prompt: "What is the capital of Japan and what currency does it use?",
  },
  {
    id: "math-calc",
    title: "Exact Calculation",
    tag: "Calculator · Math check",
    tierHint: "tools",
    mode: "balanced",
    useCollection: false,
    prompt: "Calculate the simple interest on 1,000,000 INR at 5% per year for 5 years.",
  },
  {
    id: "policy-lookup",
    title: "Company Policy Lookup",
    tag: "Document search · Cited",
    tierHint: "docs",
    mode: "balanced",
    useCollection: true,
    prompt:
      "What is the nightly hotel cap in Bengaluru, and within how many days must expense claims be submitted?",
  },
  {
    id: "policy-math",
    title: "Multi-Step Policy + Math",
    tag: "Docs + Calculator · Verified",
    tierHint: "strong",
    mode: "balanced",
    useCollection: true,
    prompt:
      "An employee stayed 2 nights in Pune at 5200 INR/night, spent 1250 INR/day on meals and 900 INR/day on transit, with a 15% corporate discount on the total. What is the reimbursable amount?",
  },
];

export function formatModelName(modelId?: string | null): string {
  if (!modelId) return "Local";
  const cleaned = modelId.includes("/") ? modelId.split("/").pop() ?? modelId : modelId;
  const known: Record<string, string> = {
    "gemini-3.5-flash-lite": "Gemini 3.5 Flash Lite",
    "gemini-4-hydrogen": "Gemini 4 Hydrogen",
    "nemotron-3-ultra-550b-a55b": "Nemotron 3 Ultra",
    "nemotron-3.5-super-vl-120b-a12b": "Nemotron 3.5 Super",
    "llama-3.3-70b-versatile": "Llama 3.3 70B",
  };
  if (known[cleaned]) return known[cleaned];
  return cleaned
    .split("-")
    .map((part) => (part.length <= 2 ? part.toUpperCase() : part[0].toUpperCase() + part.slice(1)))
    .join(" ");
}

export function formatPolicyName(policyId?: string | null): { title: string; subtitle: string } {
  if (!policyId) return { title: "Default Router", subtitle: "Automatic model selection" };
  const map: Record<string, { title: string; subtitle: string }> = {
    "laya-heads-v1": {
      title: "Trained Smart Router (Laya)",
      subtitle: "Calibrated local router trained on past task outcomes",
    },
    "laya-unadapted": {
      title: "Base Smart Router (Laya)",
      subtitle: "Zero-shot local neural router without task calibration",
    },
    "rule-baseline-v1": {
      title: "Rule-Based Router",
      subtitle: "Deterministic keyword & complexity routing rules",
    },
    "fixed-fast": {
      title: "Always Fast Model",
      subtitle: "Sends every request directly to the fast tier",
    },
    "fixed-strong": {
      title: "Always Strong Model",
      subtitle: "Sends every request to the strong reasoning tier",
    },
  };
  return (
    map[policyId] ?? {
      title: policyId
        .replace(/[-_]/g, " ")
        .replace(/\b\w/g, (c) => c.toUpperCase()),
      subtitle: "Custom routing policy",
    }
  );
}

export function formatCollectionName(id: string): string {
  if (!id) return "No documents";
  if (id === "fictional-company-v1") return "Company Policies";
  return id.replace(/[-_]/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
}

export function formatDuration(ms?: number | null): string {
  if (ms === undefined || ms === null || Number.isNaN(ms)) return "—";
  if (ms < 1000) return `${Math.round(ms)}ms`;
  return `${(ms / 1000).toFixed(1)}s`;
}

export function formatComponentLabel(component: string): string {
  switch (component) {
    case "route":
      return "Smart Router";
    case "retrieve":
      return "Docs";
    case "web_search":
      return "Web";
    case "calculate":
      return "Calculator";
    case "extract_image":
      return "Image Reader";
    case "transcribe":
      return "Audio Transcript";
    case "generate":
      return "AI Response";
    case "verify":
      return "Quality Check";
    case "escalate":
      return "Escalation";
    default:
      return component.replace(/_/g, " ");
  }
}

export function formatCheckName(name: string): string {
  const map: Record<string, string> = {
    answer_present: "Answer generated",
    arithmetic_consistency: "Math matches calculator",
    citation_existence: "Citations verified",
    document_citation: "Document source cited",
    model_verification: "Independent AI review",
    abstention_check: "Honest uncertainty check",
  };
  return map[name] ?? name.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
}

export function formatEvidenceTitle(ev: EvidenceItem): string {
  if (ev.source_type === "web" || ev.evidence_id.startsWith("web:")) {
    const title = typeof ev.metadata?.title === "string" ? ev.metadata.title.trim() : "";
    if (title) return title.length > 34 ? `${title.slice(0, 34)}…` : title;
    if (ev.source_location) {
      try {
        return new URL(ev.source_location).hostname.replace(/^www\./, "");
      } catch {
        return ev.source_location;
      }
    }
    return "Web";
  }
  if (ev.source_type === "calculation" || ev.evidence_id.startsWith("calc:")) {
    return "Calculator";
  }
  if (ev.source_type === "image") return "Image Extract";
  if (ev.source_type === "audio") return "Audio Transcript";
  const base = ev.document_id ?? ev.evidence_id.split(":")[0];
  const map: Record<string, string> = {
    "policy-meals-v1": "Meals & Dining Policy",
    "policy-lodging-v1": "Lodging & Transit Policy",
    "policy-hardware-v1": "Hardware & Equipment Policy",
    "policy-leave-v1": "Leave & Time Off Policy",
    "policy-approvals-v1": "Expense Approvals Policy",
    "policy-sla-v1": "Support SLA Policy",
  };
  return (
    map[base] ??
    base
      .replace(/-v\d+$/i, "")
      .replace(/[-_]/g, " ")
      .replace(/\b\w/g, (c) => c.toUpperCase())
  );
}

export function buildRoutingSummary(
  decision: RouteDecision | null | undefined,
  run: RunRecord | null
): string {
  if (!decision) {
    return run?.status === "running"
      ? "Analyzing your question to choose the best model and tools…"
      : "No routing decision recorded.";
  }

  const tier = decision.model_role === "strong" ? "Strong model" : "Fast model";
  const tools: string[] = [];
  if (decision.retrieval !== "none") {
    tools.push(decision.retrieval === "iterative" ? "deep document search" : "document search");
  }
  if (decision.calculator) tools.push("the calculator");
  if (decision.image_processing) tools.push("image analysis");
  if (decision.audio_processing) tools.push("audio transcription");

  const toolPhrase =
    tools.length === 0
      ? "no external tools"
      : tools.length === 1
        ? tools[0]
        : `${tools.slice(0, -1).join(", ")} and ${tools[tools.length - 1]}`;

  const verifyPhrase =
    decision.verification === "checks_and_model"
      ? "verified by an independent model"
      : "checked automatically";

  return `Routed to the ${tier} with ${toolPhrase}, ${verifyPhrase}.`;
}

export function formatRunStatus(status: string): string {
  switch (status) {
    case "completed":
      return "Done";
    case "running":
      return "Running";
    case "failed":
      return "Failed";
    case "cancelled":
      return "Stopped";
    case "budget_exhausted":
      return "Limit Reached";
    case "unresolved":
      return "Needs Review";
    default:
      return status;
  }
}

export function summarizeChecks(checks: CheckResult[]): {
  passed: number;
  failed: number;
  total: number;
} {
  let passed = 0;
  let failed = 0;
  for (const c of checks) {
    if (c.outcome === "pass") passed += 1;
    else if (c.outcome === "fail") failed += 1;
  }
  return { passed, failed, total: checks.length };
}

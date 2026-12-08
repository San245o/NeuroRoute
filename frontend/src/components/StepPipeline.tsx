import {
  AlertCircle,
  ArrowRight,
  Brain,
  Calculator,
  CheckCircle2,
  Compass,
  Database,
  Globe,
  Image as ImageIcon,
  Loader2,
  Mic,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  Zap,
} from "lucide-react";
import type {
  NodeExecutionRecord,
  PlanNode,
  RouteDecision,
  RunEvent,
  RunRecord,
} from "../types/neuroroute";
import {
  formatComponentLabel,
  formatDuration,
  formatModelName,
  summarizeChecks,
} from "../utils/format";

export interface DerivedStep {
  id: string;
  label: string;
  component: string;
  status: "pending" | "running" | "completed" | "failed";
  provider?: string | null;
  model?: string | null;
  role?: "fast" | "strong" | null;
  elapsedMs?: number;
  inTokens?: number | null;
  outTokens?: number | null;
  detail?: string;
}

export function componentIcon(component: string, size = 14, role?: "fast" | "strong" | null) {
  switch (component) {
    case "route":
      return <Compass size={size} />;
    case "retrieve":
      return <Database size={size} />;
    case "web_search":
      return <Globe size={size} />;
    case "calculate":
      return <Calculator size={size} />;
    case "extract_image":
      return <ImageIcon size={size} />;
    case "transcribe":
      return <Mic size={size} />;
    case "generate":
      return role === "strong" ? <Brain size={size} /> : <Zap size={size} />;
    case "verify":
      return <ShieldCheck size={size} />;
    case "escalate":
      return <RefreshCw size={size} />;
    default:
      return <Sparkles size={size} />;
  }
}

export function deriveSteps(run: RunRecord | null, events: RunEvent[]): DerivedStep[] {
  if (!run) return [];
  const steps: DerivedStep[] = [];
  const recordsById = new Map<string, NodeExecutionRecord>();
  for (const r of run.result?.node_records ?? []) {
    recordsById.set(r.node_id, r);
  }

  const routingEv = events.find((e) => e.type === "routing.completed");
  const decision: RouteDecision | undefined =
    run.result?.decision ?? (routingEv?.data as RouteDecision | undefined);

  if (decision) {
    const details = (decision.routing_details ?? {}) as Record<string, unknown>;
    const routerName = String(details.router ?? "router");
    const ms = details.latency_ms;
    const niceRouter =
      routerName.toLowerCase().includes("laya") || routerName.toLowerCase().includes("vega")
        ? "Laya"
        : routerName.toLowerCase().includes("rule")
          ? "Rules"
          : routerName;

    steps.push({
      id: "route",
      label: niceRouter,
      component: "route",
      status: "completed",
      provider: niceRouter,
      role: decision.model_role,
      elapsedMs: typeof ms === "number" ? ms : undefined,
    });
  } else if (run.status === "running") {
    steps.push({
      id: "route",
      label: "Router",
      component: "route",
      status: "running",
    });
  }

  const latestPlan =
    run.result?.plans && run.result.plans.length > 0
      ? run.result.plans[run.result.plans.length - 1]
      : null;

  let planNodes: PlanNode[] = latestPlan?.nodes ?? [];
  if (planNodes.length === 0) {
    const revisedEvs = events.filter((e) => e.type === "plan.revised");
    const createdEv = events.find((e) => e.type === "plan.created");
    if (revisedEvs.length > 0) {
      planNodes = ((revisedEvs[revisedEvs.length - 1].data as any)?.plan?.nodes as PlanNode[]) ?? [];
    } else if (createdEv) {
      planNodes = ((createdEv.data as any)?.nodes as PlanNode[]) ?? [];
    }
  }

  for (const node of planNodes) {
    const rec = recordsById.get(node.id);
    const startedEv = events.find((e) => e.type === "node.started" && e.node_id === node.id);
    const completedEv = events.find((e) => e.type === "node.completed" && e.node_id === node.id);
    const failedEv = events.find((e) => e.type === "node.failed" && e.node_id === node.id);

    let status: DerivedStep["status"] = "pending";
    if (rec) {
      status = rec.status === "failed" ? "failed" : "completed";
    } else if (failedEv) {
      status = "failed";
    } else if (completedEv) {
      status = "completed";
    } else if (startedEv && run.status === "running") {
      status = "running";
    }

    const nodeRole =
      node.component === "generate"
        ? ((node.parameters?.role as "fast" | "strong" | undefined) ??
          (completedEv?.data?.role as "fast" | "strong" | undefined) ??
          decision?.model_role ??
          "fast")
        : null;

    let detail: string | undefined;
    if (rec?.error) {
      detail = rec.error;
    } else if (failedEv?.data?.error) {
      detail = String(failedEv.data.error);
    } else if (
      node.component === "calculate" &&
      (rec?.output_summary?.result ?? completedEv?.data?.result) !== undefined
    ) {
      const res = rec?.output_summary?.result ?? completedEv?.data?.result;
      detail = `= ${res}`;
    } else if (
      node.component === "retrieve" &&
      (rec?.output_summary?.evidence_count ?? completedEv?.data?.evidence_count) !== undefined
    ) {
      const cnt = Number(rec?.output_summary?.evidence_count ?? completedEv?.data?.evidence_count);
      detail = `${cnt} docs`;
    } else if (
      node.component === "web_search" &&
      (rec?.output_summary?.result_count ?? completedEv?.data?.result_count) !== undefined
    ) {
      const cnt = Number(rec?.output_summary?.result_count ?? completedEv?.data?.result_count);
      detail = `${cnt} web`;
    } else if (node.component === "verify" && status === "completed") {
      const checks = run.result?.checks ?? [];
      if (checks.length > 0) {
        const s = summarizeChecks(checks);
        detail = `${s.passed}/${s.total}`;
      }
    }

    const modelName =
      rec?.model ?? (completedEv?.data?.model ? String(completedEv.data.model) : null);

    steps.push({
      id: node.id,
      label:
        node.component === "generate"
          ? modelName
            ? formatModelName(modelName)
            : nodeRole === "strong"
              ? "Strong"
              : "Fast"
          : formatComponentLabel(node.component),
      component: node.component,
      status,
      provider:
        rec?.provider ?? (completedEv?.data?.provider ? String(completedEv.data.provider) : null),
      model: modelName,
      role: nodeRole,
      elapsedMs:
        rec?.usage?.elapsed_ms ??
        (typeof completedEv?.data?.elapsed_ms === "number" ? completedEv.data.elapsed_ms : undefined),
      inTokens: rec?.usage?.input_tokens ?? null,
      outTokens: rec?.usage?.output_tokens ?? null,
      detail,
    });
  }

  return steps;
}

export function RouteFlowDiagram({
  run,
  steps,
}: {
  run: RunRecord;
  steps: DerivedStep[];
}) {
  const result = run.result;
  const budget = result?.budget;

  function nodeTone(step: DerivedStep): string {
    if (step.status === "failed") return "tone-fail";
    if (step.status === "running") return "tone-running";
    if (step.component === "route") return "tone-router";
    if (step.component === "generate") {
      return step.role === "strong" ? "tone-strong" : "tone-fast";
    }
    if (step.component === "verify") return "tone-verify";
    return "tone-tool";
  }

  return (
    <div className="route-bar">
      <div className="route-flow" role="list" aria-label="Route">
        {steps.map((step, i) => (
          <div
            key={step.id}
            className="route-flow-segment"
            style={{ animationDelay: `${i * 45}ms` }}
            role="listitem"
          >
            <div className={`route-pill ${nodeTone(step)}`} title={step.detail ?? step.model ?? ""}>
              <span className="route-pill-icon">
                {step.status === "running" ? (
                  <Loader2 size={13} className="spin" />
                ) : step.status === "failed" ? (
                  <AlertCircle size={13} />
                ) : (
                  componentIcon(step.component, 13, step.role)
                )}
              </span>
              <span className="route-pill-name">{step.label}</span>
              {step.detail && step.component !== "generate" && (
                <span className="route-pill-detail mono">{step.detail}</span>
              )}
              {step.elapsedMs !== undefined && (
                <span className="route-pill-time mono">{formatDuration(step.elapsedMs)}</span>
              )}
            </div>
            {i < steps.length - 1 && (
              <ArrowRight size={12} className="route-arrow" aria-hidden="true" />
            )}
          </div>
        ))}
      </div>

      {budget && (
        <div className="route-stats">
          <span className="mono">{budget.elapsed_seconds.toFixed(1)}s</span>
          <span className="dot-sep">·</span>
          <span className="mono">
            {budget.model_calls_used} {budget.model_calls_used === 1 ? "call" : "calls"}
          </span>
          {(result?.escalation_count ?? 0) > 0 && (
            <>
              <span className="dot-sep">·</span>
              <span className="stat-warn">↑{result?.escalation_count}</span>
            </>
          )}
        </div>
      )}
    </div>
  );
}

export function WaterfallTimeline({ steps }: { steps: DerivedStep[] }) {
  if (steps.length === 0) return null;
  const maxMs = Math.max(
    1,
    ...steps.map((s) => (typeof s.elapsedMs === "number" ? s.elapsedMs : 0))
  );

  return (
    <div className="waterfall">
      {steps.map((step) => {
        const ms = typeof step.elapsedMs === "number" ? step.elapsedMs : 0;
        const pct = Math.max(4, Math.round((ms / maxMs) * 100));
        const barTone =
          step.status === "failed"
            ? "fail"
            : step.component === "route"
              ? "router"
              : step.component === "generate"
                ? step.role === "strong"
                  ? "strong"
                  : "fast"
                : "tool";

        return (
          <div key={step.id} className="waterfall-row">
            <div className="waterfall-label">
              <span className={`waterfall-icon ${barTone}`}>
                {step.status === "running" ? (
                  <Loader2 size={12} className="spin" />
                ) : step.status === "failed" ? (
                  <AlertCircle size={12} />
                ) : step.status === "completed" ? (
                  <CheckCircle2 size={12} />
                ) : (
                  componentIcon(step.component, 12, step.role)
                )}
              </span>
              <span className="waterfall-title">{step.label}</span>
            </div>

            <div className="waterfall-track">
              <div
                className={`waterfall-fill ${barTone}`}
                style={{ width: step.elapsedMs !== undefined ? `${pct}%` : "0%" }}
              />
            </div>

            <div className="waterfall-num mono">{formatDuration(step.elapsedMs)}</div>
          </div>
        );
      })}
    </div>
  );
}

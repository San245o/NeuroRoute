import { Brain, Check, Cpu, RefreshCw, ShieldCheck, Zap } from "lucide-react";
import type { PolicyEntry, ReadinessResponse } from "../types/neuroroute";
import { formatModelName, formatPolicyName } from "../utils/format";

interface Props {
  policies: PolicyEntry[];
  readiness: ReadinessResponse | null;
  onActivate: (policyId: string) => Promise<void>;
  onRefresh: () => Promise<void>;
}

export function PoliciesPage({ policies, readiness, onActivate, onRefresh }: Props) {
  const roles = readiness?.providers.roles ?? {};

  const tiers = [
    { key: "fast", label: "Fast", icon: <Zap size={15} />, tone: "fast", info: roles.fast },
    { key: "strong", label: "Strong", icon: <Brain size={15} />, tone: "strong", info: roles.strong },
    {
      key: "verifier",
      label: "Verifier",
      icon: <ShieldCheck size={15} />,
      tone: "verify",
      info: roles.verifier,
    },
  ];

  return (
    <div className="page-container">
      <div className="page-header">
        <h2>Router</h2>
        <button type="button" className="icon-btn" onClick={onRefresh} title="Refresh">
          <RefreshCw size={14} />
        </button>
      </div>

      <div className="tier-grid">
        {tiers.map((t) => (
          <div key={t.key} className="tier-card">
            <div className="tier-card-top">
              <span className={`tier-icon ${t.tone}`}>{t.icon}</span>
              <span className={`status-dot ${t.info?.configured ? "ok" : "fail"}`} />
            </div>
            <div className="tier-card-model">
              {t.info?.configured ? formatModelName(t.info.model) : "Offline"}
            </div>
            <div className="tier-card-label">{t.label}</div>
          </div>
        ))}
      </div>

      <div className="policy-list">
        {policies.map((p) => {
          const nice = formatPolicyName(p.id);
          return (
            <div key={p.id} className={`policy-card ${p.is_active ? "active" : ""}`}>
              <div className="policy-card-head">
                <Cpu size={15} />
                <span>{nice.title}</span>
              </div>
              <button
                type="button"
                className={p.is_active ? "secondary" : "primary"}
                disabled={p.is_active}
                onClick={() => onActivate(p.id)}
              >
                {p.is_active && <Check size={13} />}
                {p.is_active ? "Active" : "Use"}
              </button>
            </div>
          );
        })}
      </div>
    </div>
  );
}

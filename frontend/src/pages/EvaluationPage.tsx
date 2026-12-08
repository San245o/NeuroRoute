import { useState } from "react";
import { BarChart3, Clock, Layers, RefreshCw, Target } from "lucide-react";
import type { EvaluationEntry } from "../types/neuroroute";
import { formatDuration, formatPolicyName } from "../utils/format";

interface Props {
  evaluations: EvaluationEntry[];
  onRefresh: () => Promise<void>;
}

export function EvaluationPage({ evaluations, onRefresh }: Props) {
  const splits = Array.from(new Set(evaluations.map((e) => e.dataset_version)));
  const [splitFilter, setSplitFilter] = useState<string>(splits.includes("test") ? "test" : "all");

  const visible =
    splitFilter === "all"
      ? evaluations
      : evaluations.filter((e) => e.dataset_version === splitFilter);

  const bestAccuracy = visible.reduce(
    (max, ev) => Math.max(max, Number(ev.metrics.overall_success_rate ?? 0)),
    0
  );
  const lowestLatency = visible.reduce((min, ev) => {
    const val = Number(ev.metrics.mean_latency_ms ?? Infinity);
    return val < min ? val : min;
  }, Infinity);
  const fewestCalls = visible.reduce((min, ev) => {
    const val = Number(ev.metrics.mean_model_calls ?? Infinity);
    return val < min ? val : min;
  }, Infinity);

  return (
    <div className="page-container">
      <div className="page-header">
        <h2>Benchmarks</h2>
        <div className="btn-group">
          <div className="mode-pills">
            <button
              type="button"
              className={`mode-pill ${splitFilter === "all" ? "active" : ""}`}
              onClick={() => setSplitFilter("all")}
            >
              All
            </button>
            {splits.map((s) => (
              <button
                key={s}
                type="button"
                className={`mode-pill ${splitFilter === s ? "active" : ""}`}
                onClick={() => setSplitFilter(s)}
                style={{ textTransform: "capitalize" }}
              >
                {s}
              </button>
            ))}
          </div>
          <button type="button" className="icon-btn" onClick={onRefresh} title="Refresh">
            <RefreshCw size={14} />
          </button>
        </div>
      </div>

      {visible.length === 0 ? (
        <div className="card empty-state">
          <BarChart3 size={20} />
          <span>No reports yet</span>
        </div>
      ) : (
        <>
          <div className="summary-cards">
            <div className="summary-card">
              <div className="summary-label">
                <Target size={13} />
                Accuracy
              </div>
              <div className="summary-value">{(bestAccuracy * 100).toFixed(1)}%</div>
            </div>
            <div className="summary-card">
              <div className="summary-label">
                <Clock size={13} />
                Fastest
              </div>
              <div className="summary-value">
                {Number.isFinite(lowestLatency) ? formatDuration(lowestLatency) : "—"}
              </div>
            </div>
            <div className="summary-card">
              <div className="summary-label">
                <Layers size={13} />
                Min Calls
              </div>
              <div className="summary-value">
                {Number.isFinite(fewestCalls) ? fewestCalls.toFixed(1) : "—"}
              </div>
            </div>
          </div>

          <div className="card">
            <table className="table">
              <thead>
                <tr>
                  <th>Strategy</th>
                  <th>Split</th>
                  <th>Accuracy</th>
                  <th>Speed</th>
                  <th>Calls</th>
                </tr>
              </thead>
              <tbody>
                {visible.map((ev) => {
                  const m = ev.metrics;
                  const rawId = String(m.system ?? ev.policy_id ?? ev.id);
                  const nice = formatPolicyName(rawId);
                  const acc =
                    m.overall_success_rate !== undefined
                      ? Math.round(Number(m.overall_success_rate) * 1000) / 10
                      : null;

                  return (
                    <tr key={ev.id}>
                      <td className="table-primary" title={rawId}>
                        {nice.title}
                      </td>
                      <td>
                        <span className="chip" style={{ textTransform: "capitalize" }}>
                          {ev.dataset_version}
                        </span>
                      </td>
                      <td style={{ minWidth: 150 }}>
                        {acc !== null ? (
                          <div className="bar-cell">
                            <div className="bar-track">
                              <div
                                className="bar-fill"
                                style={{ width: `${Math.min(100, acc)}%` }}
                              />
                            </div>
                            <span className="mono">{acc.toFixed(1)}%</span>
                          </div>
                        ) : (
                          "—"
                        )}
                      </td>
                      <td className="mono">
                        {m.mean_latency_ms !== undefined
                          ? formatDuration(Number(m.mean_latency_ms))
                          : "—"}
                      </td>
                      <td className="mono">
                        {m.mean_model_calls !== undefined
                          ? Number(m.mean_model_calls).toFixed(1)
                          : "—"}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
}

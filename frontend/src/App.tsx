import { type ReactNode, useEffect, useRef, useState } from "react";
import {
  BarChart3,
  Download,
  Menu,
  MessageSquare,
  Moon,
  Plus,
  Route,
  Sliders,
  Sun,
  X,
} from "lucide-react";
import {
  activatePolicy,
  cancelRun,
  createRun,
  fetchHistory,
  fetchPolicies,
  fetchReadiness,
  fetchRun,
  subscribeRunEvents,
} from "./api/client";
import { EvaluationPage } from "./pages/EvaluationPage";
import { PoliciesPage } from "./pages/PoliciesPage";
import { WorkspacePage } from "./pages/WorkspacePage";
import type {
  BudgetSpec,
  EvaluationEntry,
  Mode,
  PolicyEntry,
  ReadinessResponse,
  RunEvent,
  RunRecord,
} from "./types/neuroroute";
import { formatPolicyName } from "./utils/format";

type Tab = "ask" | "benchmarks" | "settings";
type Theme = "light" | "dark";

function initialTheme(): Theme {
  const saved = localStorage.getItem("neuroroute_theme");
  if (saved === "light" || saved === "dark") return saved;
  return window.matchMedia?.("(prefers-color-scheme: light)").matches ? "light" : "dark";
}

export function App() {
  const [tab, setTab] = useState<Tab>("ask");
  const [theme, setTheme] = useState<Theme>(initialTheme);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [readiness, setReadiness] = useState<ReadinessResponse | null>(null);
  const [readinessError, setReadinessError] = useState<string | null>(null);
  const [activeRun, setActiveRun] = useState<RunRecord | null>(null);
  const [events, setEvents] = useState<RunEvent[]>([]);
  const [isReplay, setIsReplay] = useState(false);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [history, setHistory] = useState<RunRecord[]>([]);
  const [policies, setPolicies] = useState<PolicyEntry[]>([]);
  const [evaluations, setEvaluations] = useState<EvaluationEntry[]>([]);
  const esRef = useRef<EventSource | null>(null);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("neuroroute_theme", theme);
  }, [theme]);

  async function refreshAll() {
    try {
      const r = await fetchReadiness();
      setReadiness(r);
      setReadinessError(null);
    } catch (err) {
      setReadinessError(err instanceof Error ? err.message : "Backend offline");
    }
    try {
      const h = await fetchHistory(25, 0);
      setHistory(h.items);
    } catch {
      // ignore initial history load failures
    }
    try {
      const p = await fetchPolicies();
      setPolicies(p.policies);
      setEvaluations(p.evaluations);
    } catch {
      // ignore initial policy load failures
    }
  }

  function attachEventStream(runId: string, replayMode: boolean) {
    esRef.current?.close();
    setEvents([]);
    setIsReplay(replayMode);
    const es = subscribeRunEvents(
      runId,
      0,
      (ev) => {
        setEvents((prev) =>
          prev.some((x) => x.sequence === ev.sequence) ? prev : [...prev, ev]
        );
        if (ev.type === "run.finished") {
          es.close();
          fetchRun(runId).then(setActiveRun).catch(() => undefined);
          refreshAll();
        }
      },
      () => {
        fetchRun(runId)
          .then((r) => {
            setActiveRun(r);
            if (r.status !== "running") {
              es.close();
            }
          })
          .catch(() => undefined);
      }
    );
    esRef.current = es;
  }

  useEffect(() => {
    refreshAll();
    const params = new URLSearchParams(window.location.search);
    const savedRun = params.get("run");
    if (savedRun) {
      fetchRun(savedRun)
        .then((r) => {
          setActiveRun(r);
          attachEventStream(r.id, r.status !== "running");
        })
        .catch(() => undefined);
    }
    return () => {
      esRef.current?.close();
    };
  }, []);

  async function handleStartRun(payload: {
    prompt: string;
    attachment_ids: string[];
    collection_id: string | null;
    web_search?: boolean | null;
    mode: Mode;
    budget: BudgetSpec;
  }) {
    setIsSubmitting(true);
    try {
      const created = await createRun(payload);
      const url = new URL(window.location.href);
      url.searchParams.set("run", created.run_id);
      window.history.replaceState({}, "", url.toString());

      const runRec = await fetchRun(created.run_id);
      setActiveRun(runRec);
      setTab("ask");
      attachEventStream(created.run_id, false);
    } finally {
      setIsSubmitting(false);
    }
  }

  async function handleCancelRun(runId: string) {
    await cancelRun(runId);
    const r = await fetchRun(runId);
    setActiveRun(r);
  }

  function handleClearRun() {
    esRef.current?.close();
    setActiveRun(null);
    setEvents([]);
    setIsReplay(false);
    const url = new URL(window.location.href);
    url.searchParams.delete("run");
    window.history.replaceState({}, "", url.toString());
    setTab("ask");
    setSidebarOpen(false);
  }

  async function handleSelectHistoryRun(runId: string) {
    const r = await fetchRun(runId);
    setActiveRun(r);
    attachEventStream(r.id, r.status !== "running");
    setTab("ask");
    setSidebarOpen(false);
  }

  function handleDownloadRun(e: React.MouseEvent, run: RunRecord) {
    e.stopPropagation();
    const blob = new Blob([JSON.stringify(run, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `neuroroute-${run.id.slice(0, 8)}.json`;
    link.click();
    URL.revokeObjectURL(url);
  }

  async function handleActivatePolicy(policyId: string) {
    await activatePolicy(policyId);
    await refreshAll();
  }

  const navItems: Array<{ key: Tab; label: string; icon: ReactNode }> = [
    { key: "ask", label: "Ask", icon: <MessageSquare size={15} /> },
    { key: "benchmarks", label: "Benchmarks", icon: <BarChart3 size={15} /> },
    { key: "settings", label: "Router", icon: <Sliders size={15} /> },
  ];

  const layaReady = readiness?.laya.status === "ready";
  const statusLabel = readinessError
    ? "Offline"
    : !readiness
      ? "Connecting…"
      : layaReady
        ? `Laya · ${readiness.laya.device === "cuda" ? "GPU" : "CPU"}`
        : "Laya";

  const activePolicyLabel = formatPolicyName(readiness?.active_policy).title;

  return (
    <div className="shell">
      {/* Mobile top bar */}
      <div className="mobile-bar">
        <button
          type="button"
          className="icon-btn"
          onClick={() => setSidebarOpen(true)}
          aria-label="Open menu"
        >
          <Menu size={16} />
        </button>
        <div className="brand-inline">
          <Route size={16} />
          <span>NeuroRoute</span>
        </div>
        <button
          type="button"
          className="icon-btn"
          onClick={() => setTheme((prev) => (prev === "dark" ? "light" : "dark"))}
          aria-label="Toggle theme"
        >
          {theme === "dark" ? <Sun size={15} /> : <Moon size={15} />}
        </button>
      </div>

      {sidebarOpen && (
        <div className="sidebar-backdrop" onClick={() => setSidebarOpen(false)} />
      )}

      {/* Left Sidebar */}
      <aside className={`sidebar ${sidebarOpen ? "open" : ""}`}>
        <div className="sidebar-top">
          <div className="brand">
            <div className="brand-mark">
              <Route size={17} />
            </div>
            <h1>NeuroRoute</h1>
          </div>
          <button
            type="button"
            className="icon-btn mobile-only"
            onClick={() => setSidebarOpen(false)}
            aria-label="Close menu"
          >
            <X size={15} />
          </button>
        </div>

        <button type="button" className="new-query-btn" onClick={handleClearRun}>
          <Plus size={15} />
          New Query
        </button>

        <nav className="sidebar-nav">
          {navItems.map((item) => (
            <button
              key={item.key}
              type="button"
              className={`nav-item ${tab === item.key ? "active" : ""}`}
              onClick={() => {
                setTab(item.key);
                setSidebarOpen(false);
              }}
            >
              {item.icon}
              <span>{item.label}</span>
            </button>
          ))}
        </nav>

        <div className="sidebar-history">
          {history.length > 0 && (
            <div className="history-list">
              {history.map((run) => {
                const text = String(run.configuration?.prompt ?? "Untitled query");
                const role = run.result?.decision?.model_role;
                const isSelected = activeRun?.id === run.id && tab === "ask";
                return (
                  <div
                    key={run.id}
                    role="button"
                    tabIndex={0}
                    className={`history-item ${isSelected ? "active" : ""}`}
                    onClick={() => void handleSelectHistoryRun(run.id)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") {
                        e.preventDefault();
                        void handleSelectHistoryRun(run.id);
                      }
                    }}
                  >
                    <span
                      className={`history-dot ${
                        run.status === "failed"
                          ? "fail"
                          : role === "strong"
                            ? "strong"
                            : "fast"
                      }`}
                      title={
                        run.status === "failed"
                          ? "Failed"
                          : role === "strong"
                            ? "Strong model"
                            : "Fast model"
                      }
                    />
                    <span className="history-text">{text}</span>
                    <button
                      type="button"
                      className="history-export"
                      onClick={(e) => handleDownloadRun(e, run)}
                      title="Export JSON"
                      aria-label="Export JSON"
                    >
                      <Download size={12} />
                    </button>
                  </div>
                );
              })}
            </div>
          )}
        </div>

        <div className="sidebar-footer">
          <button
            type="button"
            className="status-pill-btn"
            onClick={() => {
              setTab("settings");
              setSidebarOpen(false);
            }}
            title={`Active policy: ${activePolicyLabel}`}
          >
            <span
              className={`status-dot ${
                readinessError ? "fail" : layaReady ? "ok" : "warn"
              }`}
            />
            <span className="status-main">{statusLabel}</span>
          </button>

          <button
            type="button"
            className="icon-btn"
            onClick={() => setTheme((prev) => (prev === "dark" ? "light" : "dark"))}
            title={theme === "dark" ? "Switch to light mode" : "Switch to dark mode"}
            aria-label="Toggle theme"
          >
            {theme === "dark" ? <Sun size={15} /> : <Moon size={15} />}
          </button>
        </div>
      </aside>

      {/* Main Content */}
      <main className="main-area">
        {tab === "ask" && (
          <WorkspacePage
            readiness={readiness}
            collections={readiness?.collections ?? []}
            activeRun={activeRun}
            events={events}
            isReplay={isReplay}
            isSubmitting={isSubmitting}
            onStartRun={handleStartRun}
            onCancelRun={handleCancelRun}
            onClearRun={handleClearRun}
          />
        )}
        {tab === "benchmarks" && (
          <EvaluationPage evaluations={evaluations} onRefresh={refreshAll} />
        )}
        {tab === "settings" && (
          <PoliciesPage
            policies={policies}
            readiness={readiness}
            onActivate={handleActivatePolicy}
            onRefresh={refreshAll}
          />
        )}
      </main>
    </div>
  );
}

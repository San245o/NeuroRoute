import { type ReactNode, useEffect, useState } from "react";
import { createPortal } from "react-dom";
import {
  AlertCircle,
  ArrowUp,
  BookOpen,
  Brain,
  Calculator,
  Check,
  CheckCircle2,
  Compass,
  Copy,
  Cpu,
  Globe,
  History as HistoryIcon,
  Info,
  Loader2,
  Paperclip,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  Square,
  Terminal,
  X,
  Zap,
} from "lucide-react";
import { uploadAttachment } from "../api/client";
import { RouteFlowDiagram, WaterfallTimeline, deriveSteps } from "../components/StepPipeline";
import type {
  AttachmentMetadata,
  BudgetSpec,
  EvidenceItem,
  Mode,
  ReadinessResponse,
  RunEvent,
  RunRecord,
} from "../types/neuroroute";
import {
  DEMO_PRESETS,
  type DemoPreset,
  formatCheckName,
  formatCollectionName,
  formatEvidenceTitle,
  formatModelName,
} from "../utils/format";

interface Props {
  readiness: ReadinessResponse | null;
  collections: string[];
  activeRun: RunRecord | null;
  events: RunEvent[];
  isReplay: boolean;
  isSubmitting: boolean;
  onStartRun: (payload: {
    prompt: string;
    attachment_ids: string[];
    collection_id: string | null;
    web_search?: boolean | null;
    mode: Mode;
    budget: BudgetSpec;
  }) => Promise<void>;
  onCancelRun: (runId: string) => Promise<void>;
  onClearRun: () => void;
}

function extractCitedIds(text: string): Set<string> {
  const ids = new Set<string>();
  const matches = text.matchAll(/\[([a-zA-Z0-9_.:-]+)\]/g);
  for (const m of matches) {
    ids.add(m[1]);
  }
  return ids;
}

function renderInlineSegment(
  segment: string,
  byId: Map<string, EvidenceItem>,
  onSelectEvidence: (ev: EvidenceItem) => void,
  keyPrefix: string
): ReactNode[] {
  const tokens = segment.split(/(\[[a-zA-Z0-9_.:-]+\]|\*\*[^*]+\*\*|`[^`]+`)/g);
  return tokens.map((tok, idx) => {
    const key = `${keyPrefix}-${idx}`;
    const citeMatch = tok.match(/^\[([a-zA-Z0-9_.:-]+)\]$/);
    if (citeMatch) {
      const ev = byId.get(citeMatch[1]);
      if (!ev) return <span key={key}>{tok}</span>;
      return (
        <button
          key={key}
          type="button"
          className="inline-cite"
          onClick={() => onSelectEvidence(ev)}
          title="View source excerpt"
        >
          {formatEvidenceTitle(ev)}
        </button>
      );
    }
    const boldMatch = tok.match(/^\*\*([^*]+)\*\*$/);
    if (boldMatch) {
      return <strong key={key}>{boldMatch[1]}</strong>;
    }
    const codeMatch = tok.match(/^`([^`]+)`$/);
    if (codeMatch) {
      return (
        <code key={key} className="inline-code">
          {codeMatch[1]}
        </code>
      );
    }
    return <span key={key}>{tok}</span>;
  });
}

function splitTableRow(line: string): string[] {
  let trimmed = line.trim();
  if (trimmed.startsWith("|")) trimmed = trimmed.slice(1);
  if (trimmed.endsWith("|")) trimmed = trimmed.slice(0, -1);
  return trimmed.split("|").map((cell) => cell.trim());
}

function parseTableAlignments(separatorLine: string): Array<"left" | "center" | "right"> | null {
  const trimmed = separatorLine.trim();
  if (!trimmed.includes("|") && !trimmed.startsWith("-")) return null;
  const cells = splitTableRow(trimmed);
  if (cells.length === 0) return null;
  const aligns: Array<"left" | "center" | "right"> = [];
  for (const cell of cells) {
    if (!/^:?-{3,}:?$/.test(cell)) return null;
    if (cell.startsWith(":") && cell.endsWith(":")) aligns.push("center");
    else if (cell.endsWith(":")) aligns.push("right");
    else aligns.push("left");
  }
  return aligns;
}

function renderFormattedAnswer(
  text: string,
  evidence: EvidenceItem[],
  onSelectEvidence: (ev: EvidenceItem) => void
): ReactNode {
  const byId = new Map<string, EvidenceItem>();
  for (const ev of evidence) {
    byId.set(ev.evidence_id, ev);
  }

  const lines = text.split("\n");
  const blocks: ReactNode[] = [];
  let i = 0;

  while (i < lines.length) {
    const rawLine = lines[i];
    const trimmed = rawLine.trim();

    if (!trimmed) {
      blocks.push(<div key={`sp-${i}`} className="answer-spacer" />);
      i += 1;
      continue;
    }

    if (trimmed.startsWith("```")) {
      const codeLines: string[] = [];
      const startIdx = i;
      i += 1;
      while (i < lines.length && !lines[i].trim().startsWith("```")) {
        codeLines.push(lines[i]);
        i += 1;
      }
      if (i < lines.length) i += 1;
      blocks.push(
        <pre key={`code-${startIdx}`} className="answer-code">
          <code>{codeLines.join("\n")}</code>
        </pre>
      );
      continue;
    }

    if (/^(-{3,}|\*{3,}|_{3,})$/.test(trimmed)) {
      blocks.push(<hr key={`hr-${i}`} className="answer-hr" />);
      i += 1;
      continue;
    }

    if (trimmed.includes("|") && i + 1 < lines.length) {
      const aligns = parseTableAlignments(lines[i + 1]);
      if (aligns) {
        const headers = splitTableRow(trimmed);
        const rows: string[][] = [];
        const startIdx = i;
        i += 2;
        while (i < lines.length) {
          const rowTrimmed = lines[i].trim();
          if (!rowTrimmed || !rowTrimmed.includes("|")) break;
          if (/^\|?(\s*:?-{3,}:?\s*\|?)+\s*$/.test(rowTrimmed)) {
            i += 1;
            continue;
          }
          rows.push(splitTableRow(rowTrimmed));
          i += 1;
        }
        const colCount = Math.max(headers.length, aligns.length);
        blocks.push(
          <div key={`tbl-${startIdx}`} className="answer-table-wrap">
            <table className="answer-table">
              <thead>
                <tr>
                  {Array.from({ length: colCount }, (_, colIdx) => (
                    <th key={colIdx} style={{ textAlign: aligns[colIdx] ?? "left" }}>
                      {renderInlineSegment(
                        headers[colIdx] ?? "",
                        byId,
                        onSelectEvidence,
                        `th-${startIdx}-${colIdx}`
                      )}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {rows.map((row, rowIdx) => (
                  <tr key={rowIdx}>
                    {Array.from({ length: colCount }, (_, colIdx) => (
                      <td key={colIdx} style={{ textAlign: aligns[colIdx] ?? "left" }}>
                        {renderInlineSegment(
                          row[colIdx] ?? "",
                          byId,
                          onSelectEvidence,
                          `td-${startIdx}-${rowIdx}-${colIdx}`
                        )}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        );
        continue;
      }
    }

    const bulletMatch = rawLine.match(/^(\s*)[-*•]\s+(.*)$/);
    if (bulletMatch) {
      const indentLevel = Math.min(3, Math.floor(bulletMatch[1].length / 2));
      blocks.push(
        <div
          key={`li-${i}`}
          className="answer-bullet"
          style={indentLevel > 0 ? { paddingLeft: `${4 + indentLevel * 16}px` } : undefined}
        >
          <span className="answer-bullet-dot">•</span>
          <span>{renderInlineSegment(bulletMatch[2].trim(), byId, onSelectEvidence, `li-${i}`)}</span>
        </div>
      );
      i += 1;
      continue;
    }

    const headingMatch = trimmed.match(/^#{1,3}\s+(.*)$/);
    if (headingMatch) {
      blocks.push(
        <div key={`hd-${i}`} className="answer-heading">
          {renderInlineSegment(headingMatch[1], byId, onSelectEvidence, `hd-${i}`)}
        </div>
      );
      i += 1;
      continue;
    }

    blocks.push(
      <div key={`p-${i}`} className="answer-line">
        {renderInlineSegment(trimmed, byId, onSelectEvidence, `p-${i}`)}
      </div>
    );
    i += 1;
  }

  return blocks;
}

export function WorkspacePage({
  readiness,
  collections,
  activeRun,
  events,
  isReplay,
  isSubmitting,
  onStartRun,
  onCancelRun,
  onClearRun,
}: Props) {
  const [prompt, setPrompt] = useState("");
  const [collectionId, setCollectionId] = useState<string>("");
  const [webSearch, setWebSearch] = useState<boolean>(false);
  const [mode, setMode] = useState<Mode>("balanced");
  const [showLimits, setShowLimits] = useState(false);
  const [showDetails, setShowDetails] = useState(false);
  const [showRawEvents, setShowRawEvents] = useState(false);
  const [selectedEvidence, setSelectedEvidence] = useState<EvidenceItem | null>(null);
  const [copied, setCopied] = useState(false);
  const [maxCalls, setMaxCalls] = useState<number>(4);
  const [maxTokens, setMaxTokens] = useState<number>(3000);
  const [deadline, setDeadline] = useState<number>(60);
  const [attachments, setAttachments] = useState<AttachmentMetadata[]>([]);
  const [uploadError, setUploadError] = useState<string | null>(null);

  useEffect(() => {
    setShowDetails(false);
    setShowRawEvents(false);
    setSelectedEvidence(null);
    setCopied(false);
  }, [activeRun?.id]);

  useEffect(() => {
    if (!showDetails) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setShowDetails(false);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [showDetails]);

  const isRunning = activeRun?.status === "running";
  const result = activeRun?.result;
  const steps = deriveSteps(activeRun, events);
  const roles = readiness?.providers.roles ?? {};
  const tavilyConfigured = Boolean(readiness?.providers.tavily?.configured);
  const runPrompt = String(activeRun?.configuration?.prompt ?? "");

  const allEvidence = result?.evidence ?? [];
  const citedIds = result?.answer ? extractCitedIds(result.answer) : new Set<string>();
  const citedEvidence = allEvidence.filter((ev) => citedIds.has(ev.evidence_id));
  const displayEvidence = citedEvidence.length > 0 ? citedEvidence : allEvidence;

  async function handleFileChange(e: React.ChangeEvent<HTMLInputElement>) {
    const files = e.target.files;
    if (!files || files.length === 0) return;
    setUploadError(null);
    try {
      const meta = await uploadAttachment(files[0]);
      setAttachments((prev) => [...prev, meta]);
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : "Upload failed.");
    } finally {
      e.target.value = "";
    }
  }

  async function runQuery(text: string, overrideMode?: Mode, overrideCollection?: string | null) {
    if (!text.trim() || isSubmitting) return;
    await onStartRun({
      prompt: text.trim(),
      attachment_ids: attachments.map((a) => a.id),
      collection_id: overrideCollection !== undefined ? overrideCollection : collectionId || null,
      web_search: webSearch ? true : null,
      mode: overrideMode ?? mode,
      budget: {
        max_model_calls: maxCalls,
        max_output_tokens_total: maxTokens,
        deadline_seconds: deadline,
      },
    });
    setPrompt("");
    setAttachments([]);
  }

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    await runQuery(prompt);
  }

  async function handlePresetClick(preset: DemoPreset) {
    const targetCollection = preset.useCollection ? collections[0] ?? null : null;
    setMode(preset.mode);
    setCollectionId(targetCollection ?? "");
    await runQuery(preset.prompt, preset.mode, targetCollection);
  }

  function handleKeyDown(e: React.KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (prompt.trim() && !isSubmitting) {
        void runQuery(prompt);
      }
    }
  }

  function handleCopy() {
    if (!result?.answer) return;
    navigator.clipboard.writeText(result.answer).catch(() => undefined);
    setCopied(true);
    setTimeout(() => setCopied(false), 1600);
  }

  return (
    <div className="ask-layout">
      <div className="ask-stage">
        {!activeRun ? (
          <div className="welcome-view">
            <h2 className="welcome-title">NeuroRoute</h2>

            {readiness && (
              <div className="stack-strip" aria-label="Active models">
                <span className="stack-pill router">
                  <Cpu size={13} />
                  Laya · {readiness.laya.device === "cuda" ? "GPU" : "CPU"}
                </span>
                <span className="stack-sep">→</span>
                <span className="stack-pill fast">
                  <Zap size={13} />
                  {roles.fast?.configured ? formatModelName(roles.fast.model) : "Fast off"}
                </span>
                <span className="stack-pill strong">
                  <Brain size={13} />
                  {roles.strong?.configured ? formatModelName(roles.strong.model) : "Strong off"}
                </span>
                <span className="stack-pill verify">
                  <ShieldCheck size={13} />
                  {roles.verifier?.configured ? formatModelName(roles.verifier.model) : "Local"}
                </span>
              </div>
            )}

            <div className="preset-grid">
              {DEMO_PRESETS.map((preset, i) => (
                <button
                  key={preset.id}
                  type="button"
                  className="preset-card"
                  style={{ animationDelay: `${i * 55}ms` }}
                  disabled={isSubmitting}
                  onClick={() => void handlePresetClick(preset)}
                >
                  <span className={`preset-icon ${preset.tierHint}`}>
                    {preset.tierHint === "fast" && <Zap size={14} />}
                    {preset.tierHint === "tools" && <Calculator size={14} />}
                    {preset.tierHint === "docs" && <BookOpen size={14} />}
                    {preset.tierHint === "strong" && <Sparkles size={14} />}
                  </span>
                  <span className="preset-title">{preset.title}</span>
                </button>
              ))}
            </div>
          </div>
        ) : (
          <div className="run-view">
            <div className="prompt-banner">
              <div className="prompt-banner-text">{runPrompt || "Untitled"}</div>
              <div className="prompt-banner-meta">
                {isReplay && (
                  <span className="chip warn">
                    <HistoryIcon size={11} />
                    Replay
                  </span>
                )}
                <button
                  type="button"
                  className="ghost-btn"
                  onClick={() => setShowDetails(true)}
                  title="Inspect timing & events"
                >
                  <Info size={13} />
                  Details
                </button>
                {result?.answer && (
                  <button
                    type="button"
                    className="icon-pill"
                    onClick={handleCopy}
                    title={copied ? "Copied" : "Copy answer"}
                    aria-label="Copy answer"
                  >
                    {copied ? <Check size={13} /> : <Copy size={13} />}
                  </button>
                )}
                <button
                  type="button"
                  className="icon-pill"
                  onClick={onClearRun}
                  title="New query"
                  aria-label="New query"
                >
                  <X size={14} />
                </button>
              </div>
            </div>

            <RouteFlowDiagram run={activeRun} steps={steps} />

            <div className="answer-card">
              {result?.answer ? (
                <div className="answer-body">
                  {renderFormattedAnswer(result.answer, allEvidence, (ev) =>
                    setSelectedEvidence((prev) =>
                      prev?.evidence_id === ev.evidence_id ? null : ev
                    )
                  )}
                </div>
              ) : activeRun.status === "running" ? (
                <div className="answer-loading">
                  <Loader2 size={15} className="spin" />
                  <span>Thinking…</span>
                </div>
              ) : (
                <div className="answer-error">
                  <AlertCircle size={15} />
                  <span>{result?.error ?? "No response."}</span>
                </div>
              )}

              {displayEvidence.length > 0 && (
                <div className="sources-block">
                  <div className="sources-row">
                    {displayEvidence.map((ev) => {
                      const isActive = selectedEvidence?.evidence_id === ev.evidence_id;
                      return (
                        <button
                          key={ev.evidence_id}
                          type="button"
                          className={`source-pill ${isActive ? "active" : ""}`}
                          onClick={() =>
                            setSelectedEvidence((prev) =>
                              prev?.evidence_id === ev.evidence_id ? null : ev
                            )
                          }
                        >
                          {ev.source_type === "web" ? (
                            <Globe size={12} />
                          ) : ev.source_type === "calculation" ? (
                            <Calculator size={12} />
                          ) : (
                            <BookOpen size={12} />
                          )}
                          {formatEvidenceTitle(ev)}
                        </button>
                      );
                    })}
                  </div>

                  {selectedEvidence && (
                    <div className="source-preview">
                      <div className="source-preview-head">
                        <span className="source-preview-title">
                          {formatEvidenceTitle(selectedEvidence)}
                        </span>
                        <div className="source-preview-actions">
                          {selectedEvidence.source_type === "web" &&
                            selectedEvidence.source_location && (
                              <a
                                href={selectedEvidence.source_location}
                                target="_blank"
                                rel="noreferrer"
                                className="ghost-btn"
                                style={{ textDecoration: "none" }}
                              >
                                Open link
                              </a>
                            )}
                          <button
                            type="button"
                            className="icon-pill"
                            onClick={() => setSelectedEvidence(null)}
                            aria-label="Close excerpt"
                          >
                            <X size={12} />
                          </button>
                        </div>
                      </div>
                      <div className="source-preview-text">{selectedEvidence.text}</div>
                    </div>
                  )}
                </div>
              )}
            </div>

            {showDetails &&
              createPortal(
                <div
                  className="modal-backdrop"
                  onClick={() => setShowDetails(false)}
                  role="dialog"
                  aria-modal="true"
                  aria-label="Execution details"
                >
                  <div className="modal-card" onClick={(e) => e.stopPropagation()}>
                    <div className="modal-head">
                      <span>Details</span>
                      <button
                        type="button"
                        className="icon-pill"
                        onClick={() => setShowDetails(false)}
                        aria-label="Close details"
                      >
                        <X size={14} />
                      </button>
                    </div>

                    <div className="modal-body">
                      <WaterfallTimeline steps={steps} />

                      {result?.checks && result.checks.length > 0 && (
                        <div className="checks-row">
                          {result.checks.map((chk, idx) => (
                            <span
                              key={`${chk.name}-${idx}`}
                              className={`chip ${
                                chk.outcome === "pass"
                                  ? "ok"
                                  : chk.outcome === "fail"
                                    ? "fail"
                                    : "warn"
                              }`}
                              title={chk.detail}
                            >
                              {chk.outcome === "pass" ? (
                                <CheckCircle2 size={11} />
                              ) : (
                                <AlertCircle size={11} />
                              )}
                              {formatCheckName(chk.name)}
                            </span>
                          ))}
                        </div>
                      )}

                      <div>
                        <button
                          type="button"
                          className="ghost-btn"
                          onClick={() => setShowRawEvents((prev) => !prev)}
                        >
                          <Terminal size={12} />
                          Events ({events.length})
                        </button>

                        {showRawEvents && (
                          <div className="raw-table-wrap">
                            <table className="table">
                              <tbody>
                                {events.map((ev) => (
                                  <tr key={ev.sequence}>
                                    <td className="mono muted">{ev.sequence}</td>
                                    <td className="mono">{ev.type}</td>
                                    <td className="mono muted">{ev.node_id ?? "—"}</td>
                                    <td className="mono muted">
                                      {JSON.stringify(ev.data).slice(0, 120)}
                                    </td>
                                  </tr>
                                ))}
                              </tbody>
                            </table>
                          </div>
                        )}
                      </div>
                    </div>
                  </div>
                </div>,
                document.body
              )}
          </div>
        )}
      </div>

      <form className="composer" onSubmit={handleSubmit}>
        {(attachments.length > 0 || uploadError) && (
          <div className="composer-attachments">
            {attachments.map((att) => (
              <span key={att.id} className="chip">
                <Paperclip size={11} />
                {att.filename}
                <button
                  type="button"
                  className="chip-remove"
                  onClick={() =>
                    setAttachments((prev) => prev.filter((item) => item.id !== att.id))
                  }
                  aria-label="Remove attachment"
                >
                  <X size={11} />
                </button>
              </span>
            ))}
            {uploadError && <span className="chip fail">{uploadError}</span>}
          </div>
        )}

        <textarea
          id="prompt-input"
          rows={2}
          value={prompt}
          onChange={(e) => setPrompt(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder="Ask anything…"
        />

        <div className={`limits-collapse ${showLimits ? "open" : ""}`}>
          <div className="limits-bar">
            <div className="limit-field">
              <label htmlFor="max-calls">Calls</label>
              <input
                id="max-calls"
                type="number"
                min={1}
                max={10}
                value={maxCalls}
                onChange={(e) => setMaxCalls(Number(e.target.value))}
              />
            </div>
            <div className="limit-field">
              <label htmlFor="max-tokens">Tokens</label>
              <input
                id="max-tokens"
                type="number"
                min={64}
                max={16000}
                value={maxTokens}
                onChange={(e) => setMaxTokens(Number(e.target.value))}
              />
            </div>
            <div className="limit-field">
              <label htmlFor="deadline-s">Timeout (s)</label>
              <input
                id="deadline-s"
                type="number"
                min={5}
                max={300}
                value={deadline}
                onChange={(e) => setDeadline(Number(e.target.value))}
              />
            </div>
          </div>
        </div>

        <div className="composer-bar">
          <div className="composer-controls">
            <div className="mode-pills" role="group" aria-label="Mode">
              {(
                [
                  ["fast", "Fast", <Zap key="f" size={12} />],
                  ["balanced", "Auto", <Compass key="b" size={12} />],
                  ["careful", "Careful", <ShieldCheck key="c" size={12} />],
                ] as const
              ).map(([key, label, icon]) => (
                <button
                  key={key}
                  type="button"
                  className={`mode-pill ${mode === key ? "active" : ""}`}
                  onClick={() => setMode(key)}
                >
                  {icon}
                  {label}
                </button>
              ))}
            </div>

            {collections.length > 0 && (
              <button
                type="button"
                className={`toggle-pill ${collectionId ? "active" : ""}`}
                onClick={() => setCollectionId((prev) => (prev ? "" : collections[0]))}
                title="Company documents"
              >
                <BookOpen size={12} />
                {formatCollectionName(collections[0])}
              </button>
            )}

            <button
              type="button"
              className={`toggle-pill ${webSearch ? "active" : ""}`}
              onClick={() => setWebSearch((prev) => !prev)}
              title={
                tavilyConfigured
                  ? "Force Tavily web search"
                  : "Add TAVILY_API_KEY in .env to enable web search"
              }
            >
              <Globe size={12} />
              Web
            </button>

            <label className="icon-pill" htmlFor="file-upload" title="Attach">
              <Paperclip size={13} />
            </label>
            <input
              id="file-upload"
              type="file"
              onChange={handleFileChange}
              style={{ display: "none" }}
            />

            <button
              type="button"
              className={`icon-pill ${showLimits ? "active" : ""}`}
              onClick={() => setShowLimits((prev) => !prev)}
              title="Limits"
            >
              <SlidersHorizontal size={13} />
            </button>
          </div>

          <div className="composer-submit">
            {isRunning && activeRun ? (
              <button
                type="button"
                className="stop-btn"
                onClick={() => onCancelRun(activeRun.id)}
              >
                <Square size={12} />
                Stop
              </button>
            ) : (
              <button
                type="submit"
                className="send-btn"
                disabled={isSubmitting || !prompt.trim()}
                aria-label="Send"
              >
                {isSubmitting ? <Loader2 size={15} className="spin" /> : <ArrowUp size={15} />}
              </button>
            )}
          </div>
        </div>
      </form>
    </div>
  );
}

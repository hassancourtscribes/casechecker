"use client";

import axios from "axios";
import { useCallback, useEffect, useMemo, useState } from "react";

const API_BASE =
  process.env.NEXT_PUBLIC_CASECHECKER_API ?? "http://localhost:8000";

type EvidenceChunk = {
  chunk_id: string;
  file_id: string;
  filename: string;
  score: number;
  text: string;
};

type ConflictingExcerpt = {
  statement_excerpt: string;
  evidence_chunk_id: string;
  evidence_excerpt: string;
  source_filename: string;
};

type StatementResult = {
  statement_index: number;
  statement_id?: string | null;
  statement_text: string;
  speaker?: string | null;
  start_time?: number | null;
  end_time?: number | null;
  sentence_class?: string | null;
  contradiction: boolean;
  confidence: number;
  explanation: string;
  insufficient_evidence: boolean;
  conflicting_excerpts: ConflictingExcerpt[];
  retrieved_evidence: EvidenceChunk[];
};

type AnalyzeResponse = {
  vector_store_id: string;
  results: StatementResult[];
  utterances_total: number;
  utterances_analyzed: number;
  capped: boolean;
  analysis_run_id?: string | null;
};

type BatchTiming = {
  batch_number: number;
  statement_count: number;
  duration_ms: number;
};

type IndexingMetrics = {
  file_batch_id: string;
  file_count: number;
  upload_duration_ms: number;
  indexing_duration_ms: number;
  total_duration_ms: number;
};

type AnalysisSettings = {
  model_name: string;
  batch_size: number;
  context_window: number;
  max_utterances?: number | null;
};

type AnalysisComment = {
  id: string;
  body: string;
  created_at: string;
};

type AnalysisRunSummary = {
  id: string;
  created_at: string;
  vector_store_id: string;
  model_name: string;
  utterances_total: number;
  utterances_analyzed: number;
  contradiction_count: number;
  insufficient_evidence_count: number;
  comment_count: number;
  settings: AnalysisSettings;
  analysis_duration_ms?: number | null;
};

type TranscriptStatement = {
  text?: string | null;
  statement?: string | null;
  id?: string | null;
  seqId?: number | null;
  speaker?: string | null;
  startTime?: number | null;
  endTime?: number | null;
  sentenceClass?: string | null;
};

type AnalysisRunDetail = {
  id: string;
  created_at: string;
  vector_store_id: string;
  settings: AnalysisSettings;
  transcript: TranscriptStatement[];
  results: StatementResult[];
  utterances_total: number;
  utterances_analyzed: number;
  capped: boolean;
  contradiction_count: number;
  insufficient_evidence_count: number;
  analysis_duration_ms?: number | null;
  indexing?: IndexingMetrics | null;
  batch_timings: BatchTiming[];
  comments: AnalysisComment[];
};

function formatDuration(ms: number | null | undefined): string | null {
  if (ms == null) return null;
  if (ms < 1000) return `${ms} ms`;
  return `${(ms / 1000).toFixed(ms >= 10000 ? 1 : 2)} s`;
}

function formatAxiosError(e: unknown): string {
  if (!axios.isAxiosError(e)) return String(e);
  const d = e.response?.data as { detail?: unknown } | undefined;
  if (d && typeof d === "object" && "detail" in d) {
    const det = d.detail;
    if (typeof det === "string") return det;
    return JSON.stringify(det);
  }
  if (
    e.code === "ECONNABORTED" ||
    /timeout/i.test(e.message) ||
    /timeout/i.test(String(e.cause))
  ) {
    return "Request timed out. For long transcripts use a 3h client timeout, or set CASECHECKER_MAX_UTTERANCES in the API .env to analyze only the first N lines.";
  }
  return e.message;
}

function formatTimeRange(
  start: number | null | undefined,
  end: number | null | undefined,
): string | null {
  if (start == null && end == null) return null;
  if (start != null && end != null) {
    return `${start.toFixed(2)}s – ${end.toFixed(2)}s`;
  }
  if (start != null) return `${start.toFixed(2)}s`;
  if (end != null) return `${end.toFixed(2)}s`;
  return null;
}

export default function Home() {
  const [files, setFiles] = useState<File[]>([]);
  const [transcriptFile, setTranscriptFile] = useState<File | null>(null);
  const [uploadInfo, setUploadInfo] = useState<string | null>(null);
  const [loading, setLoading] = useState<string | null>(null);
  const [analyzeNote, setAnalyzeNote] = useState<string | null>(null);
  const [streamProgress, setStreamProgress] = useState<{
    current: number;
    total: number;
  } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [results, setResults] = useState<AnalyzeResponse | null>(null);
  const [savedRuns, setSavedRuns] = useState<AnalysisRunSummary[]>([]);
  const [historyEnabled, setHistoryEnabled] = useState(true);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [activeRun, setActiveRun] = useState<AnalysisRunDetail | null>(null);
  const [commentDraft, setCommentDraft] = useState("");
  const [commentSaving, setCommentSaving] = useState(false);

  const applyRunDetail = useCallback((detail: AnalysisRunDetail) => {
    setActiveRun(detail);
    setResults({
      vector_store_id: detail.vector_store_id,
      results: detail.results,
      utterances_total: detail.utterances_total,
      utterances_analyzed: detail.utterances_analyzed,
      capped: detail.capped,
      analysis_run_id: detail.id,
    });
  }, []);

  const loadHistory = useCallback(async () => {
    setHistoryLoading(true);
    try {
      const res = await axios.get<AnalysisRunSummary[]>(`${API_BASE}/analysis-runs`);
      setSavedRuns(res.data);
      setHistoryEnabled(true);
    } catch (e: unknown) {
      if (axios.isAxiosError(e) && e.response?.status === 503) {
        setHistoryEnabled(false);
        setSavedRuns([]);
      } else {
        setError(formatAxiosError(e));
      }
    } finally {
      setHistoryLoading(false);
    }
  }, []);

  const loadRun = useCallback(
    async (runId: string) => {
      try {
        const res = await axios.get<AnalysisRunDetail>(`${API_BASE}/analysis-runs/${runId}`);
        applyRunDetail(res.data);
      } catch (e: unknown) {
        setError(formatAxiosError(e));
      }
    },
    [applyRunDetail],
  );

  const saveComment = useCallback(async () => {
    if (!activeRun) return;
    const body = commentDraft.trim();
    if (!body) return;
    setCommentSaving(true);
    try {
      await axios.post<AnalysisComment>(`${API_BASE}/analysis-runs/${activeRun.id}/comments`, {
        body,
      });
      setCommentDraft("");
      await Promise.all([loadHistory(), loadRun(activeRun.id)]);
    } catch (e: unknown) {
      setError(formatAxiosError(e));
    } finally {
      setCommentSaving(false);
    }
  }, [activeRun, commentDraft, loadHistory, loadRun]);

  useEffect(() => {
    void loadHistory();
  }, [loadHistory]);

  const uploadFiles = useCallback(async () => {
    setError(null);
    setUploadInfo(null);
    if (!files.length) {
      setError("Choose at least one case file.");
      return;
    }
    setLoading("upload");
    try {
      const formData = new FormData();
      for (const f of files) {
        formData.append("files", f);
      }
      const res = await axios.post<{
        vector_store_id: string;
        file_batch_id: string;
        file_count: number;
        status: string;
        upload_duration_ms?: number;
        indexing_duration_ms?: number;
        total_duration_ms?: number;
      }>(`${API_BASE}/upload-files/`, formData);
      const totalLabel = formatDuration(res.data.total_duration_ms);
      const indexLabel = formatDuration(res.data.indexing_duration_ms);
      setUploadInfo(
        `Indexed ${res.data.file_count} file(s)${
          totalLabel ? ` in ${totalLabel}` : ""
        }${indexLabel ? ` (indexing ${indexLabel})` : ""}. Ready to analyze.`,
      );
    } catch (e: unknown) {
      setError(formatAxiosError(e));
    } finally {
      setLoading(null);
    }
  }, [files]);

  const analyzeTranscript = useCallback(async () => {
    setError(null);
    setResults(null);
    setActiveRun(null);
    setAnalyzeNote(null);
    setStreamProgress(null);
    if (!transcriptFile) {
      setError("Choose a transcript JSON file.");
      return;
    }
    let parsed: unknown;
    try {
      const raw = await transcriptFile.text();
      parsed = JSON.parse(raw);
    } catch {
      setError("Could not read or parse the JSON file.");
      return;
    }
    setLoading("analyze");
    setAnalyzeNote(
      "Processing statements in small batches with rolling context — results appear below as each batch finishes.",
    );
    try {
      const res = await fetch(`${API_BASE}/analyze-transcript-stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(parsed),
      });
      if (!res.ok) {
        const errBody = (await res.json().catch(() => ({}))) as {
          detail?: unknown;
        };
        const detail = errBody.detail;
        throw new Error(
          typeof detail === "string"
            ? detail
            : JSON.stringify(detail ?? res.statusText),
        );
      }
      if (!res.body) throw new Error("Empty response from server.");

      const reader = res.body.getReader();
      const dec = new TextDecoder();
      let buf = "";

      const handleLine = (line: string) => {
        let msg: {
          type: string;
          detail?: string;
          vector_store_id?: string;
          utterances_total?: number;
          utterances_to_process?: number;
          capped?: boolean;
          analysis_run_id?: string;
          progress?: number;
          total?: number;
          data?: StatementResult;
        };
        try {
          msg = JSON.parse(line) as typeof msg;
        } catch {
          throw new Error("Invalid NDJSON line from server");
        }
        if (msg.type === "error") {
          throw new Error(msg.detail ?? "Stream error");
        }
        if (msg.type === "meta") {
          setResults({
            vector_store_id: msg.vector_store_id ?? "",
            results: [],
            utterances_total: msg.utterances_total ?? 0,
            utterances_analyzed: 0,
            capped: msg.capped ?? false,
          });
          const n = msg.utterances_to_process ?? 0;
          if (n > 0) setStreamProgress({ current: 0, total: n });
        }
        if (msg.type === "result" && msg.data) {
          setStreamProgress({
            current: msg.progress ?? 0,
            total: msg.total ?? 0,
          });
          setResults((prev) => {
            if (!prev) return prev;
            const nextRows = [...prev.results, msg.data as StatementResult];
            return {
              ...prev,
              results: nextRows,
              utterances_analyzed: nextRows.length,
            };
          });
        }
        if (msg.type === "done" && msg.analysis_run_id) {
          void Promise.all([loadHistory(), loadRun(msg.analysis_run_id)]);
        }
      };

      while (true) {
        const { done, value } = await reader.read();
        if (value) buf += dec.decode(value, { stream: true });
        let nl: number;
        while ((nl = buf.indexOf("\n")) >= 0) {
          const line = buf.slice(0, nl).trim();
          buf = buf.slice(nl + 1);
          if (line) handleLine(line);
        }
        if (done) {
          const tail = buf.trim();
          if (tail) handleLine(tail);
          break;
        }
      }
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e));
      setResults(null);
    } finally {
      setLoading(null);
      setAnalyzeNote(null);
      setStreamProgress(null);
    }
  }, [loadHistory, loadRun, transcriptFile]);

  const summary = useMemo(() => {
    if (!results) return null;
    const rows = results.results;
    const contradictions = rows.filter((r) => r.contradiction).length;
    const weak = rows.filter((r) => r.insufficient_evidence).length;
    return {
      analyzed: rows.length,
      utterancesTotal: results.utterances_total ?? rows.length,
      contradictions,
      weak,
      capped: results.capped ?? false,
    };
  }, [results]);

  return (
    <div className="min-h-screen bg-zinc-950 text-zinc-100">
      <div className="mx-auto max-w-3xl px-5 py-10 pb-24">
        <header className="mb-10 border-b border-zinc-800 pb-8">
          <h1 className="text-2xl font-semibold tracking-tight text-white">
            CaseChecker
          </h1>
          <p className="mt-2 text-sm text-zinc-500">
            Demo: upload case PDFs → upload transcript JSON (
            <code className="font-mono text-zinc-400">events[]</code> with{" "}
            <code className="font-mono text-zinc-400">text</code>) → run analysis.
            By default only the <strong className="text-zinc-300">first few lines</strong> are
            checked so the demo stays quick.
          </p>
        </header>

        {error && (
          <div className="mb-6 rounded-lg border border-red-900/60 bg-red-950/50 px-4 py-3 text-sm text-red-200">
            {error}
          </div>
        )}

        <section className="mb-10 space-y-3">
          <h2 className="text-sm font-medium uppercase tracking-wider text-zinc-500">
            1. Case files
          </h2>
          <input
            type="file"
            multiple
            className="block w-full max-w-md text-sm text-zinc-300 file:mr-3 file:rounded-md file:border-0 file:bg-zinc-800 file:px-3 file:py-1.5 file:text-sm file:text-zinc-200 hover:file:bg-zinc-700"
            onChange={(e) => setFiles(e.target.files ? [...e.target.files] : [])}
          />
          <button
            type="button"
            disabled={loading !== null}
            onClick={uploadFiles}
            className="rounded-lg bg-emerald-600 px-4 py-2 text-sm font-medium text-white hover:bg-emerald-500 disabled:opacity-40"
          >
            {loading === "upload" ? "Indexing…" : "Upload & index"}
          </button>
          {uploadInfo && (
            <p className="text-sm text-emerald-400/90">{uploadInfo}</p>
          )}
        </section>

        <section className="mb-10 space-y-3">
          <h2 className="text-sm font-medium uppercase tracking-wider text-zinc-500">
            2. Transcript JSON
          </h2>
          <input
            type="file"
            accept="application/json,.json"
            className="block w-full max-w-md text-sm text-zinc-300 file:mr-3 file:rounded-md file:border-0 file:bg-zinc-800 file:px-3 file:py-1.5 file:text-sm file:text-zinc-200 hover:file:bg-zinc-700"
            onChange={(e) => setTranscriptFile(e.target.files?.[0] ?? null)}
          />
          <button
            type="button"
            disabled={loading !== null}
            onClick={analyzeTranscript}
            className="rounded-lg border border-zinc-700 bg-zinc-900 px-4 py-2 text-sm font-medium text-zinc-100 hover:bg-zinc-800 disabled:opacity-40"
          >
            {loading === "analyze" ? "Analyzing…" : "Analyze statements"}
          </button>
          {loading === "analyze" && analyzeNote && (
            <p className="max-w-xl text-xs leading-relaxed text-amber-200/90">
              {analyzeNote}
            </p>
          )}
          {loading === "analyze" &&
            streamProgress &&
            streamProgress.total > 0 && (
              <div className="max-w-md space-y-1.5 pt-1">
                <div className="flex justify-between text-xs text-zinc-500">
                  <span>Statements completed</span>
                  <span className="font-mono">
                    {streamProgress.current} / {streamProgress.total}
                  </span>
                </div>
                <div className="h-2 overflow-hidden rounded-full bg-zinc-800">
                  <div
                    className="h-full rounded-full bg-emerald-600 transition-[width] duration-500"
                    style={{
                      width: `${Math.min(100, (streamProgress.current / streamProgress.total) * 100)}%`,
                    }}
                  />
                </div>
              </div>
            )}
        </section>

        {!historyEnabled && (
          <div className="mb-10 rounded-lg border border-amber-900/50 bg-amber-950/30 px-4 py-3 text-sm text-amber-100/90">
            Analysis history is disabled until the API has a{" "}
            <code className="font-mono text-amber-200">DATABASE_URL</code>.
          </div>
        )}

        {results != null && (
          <section className="space-y-6">
            <h2 className="text-sm font-medium uppercase tracking-wider text-zinc-500">
              3. Results
            </h2>

            <div className="rounded-lg border border-zinc-800 bg-zinc-900/50 px-3 py-2 text-xs text-zinc-400">
              {summary && (
                <p className="flex flex-wrap gap-x-4 gap-y-1">
                  <span>
                    Lines in file:{" "}
                    <strong className="text-zinc-200">{summary.utterancesTotal}</strong>
                  </span>
                  <span>
                    Checked:{" "}
                    <strong className="text-zinc-200">{summary.analyzed}</strong>
                  </span>
                  <span className="text-amber-300/90">
                    Flags: {summary.contradictions}
                  </span>
                </p>
              )}
              {summary?.capped && (
                <p className="mt-2 text-amber-200/80">
                  Demo limit: not all lines were scanned. For the full transcript,
                  set <code className="font-mono">CASECHECKER_MAX_UTTERANCES=0</code> in
                  the API <code className="font-mono">.env</code> (slower).
                </p>
              )}
              {activeRun && (
                <p className="mt-2 text-zinc-500">
                  Saved run{" "}
                  <code className="font-mono text-zinc-300">{activeRun.id}</code> using{" "}
                  <code className="font-mono text-zinc-300">
                    {activeRun.settings.model_name}
                  </code>
                  , batch size{" "}
                  <code className="font-mono text-zinc-300">
                    {activeRun.settings.batch_size}
                  </code>
                  , context window{" "}
                  <code className="font-mono text-zinc-300">
                    {activeRun.settings.context_window}
                  </code>
                  {activeRun.analysis_duration_ms != null
                    ? `, total analysis time ${formatDuration(activeRun.analysis_duration_ms)}.`
                    : "."}
                </p>
              )}
            </div>

            {activeRun && (activeRun.indexing || activeRun.batch_timings.length > 0) && (
              <div className="rounded-xl border border-zinc-800 bg-zinc-900/40 p-4">
                <p className="text-[11px] font-medium uppercase tracking-wide text-zinc-500">
                  Runtime Metrics
                </p>
                {activeRun.indexing && (
                  <div className="mt-3 rounded-lg border border-zinc-800 bg-black/20 px-3 py-3 text-sm text-zinc-300">
                    <p className="font-medium text-zinc-200">Vector store indexing</p>
                    <p className="mt-1 text-xs text-zinc-500">
                      Batch <code className="font-mono">{activeRun.indexing.file_batch_id}</code> ·
                      Files {activeRun.indexing.file_count}
                    </p>
                    <p className="mt-2">
                      Upload {formatDuration(activeRun.indexing.upload_duration_ms)} · Indexing{" "}
                      {formatDuration(activeRun.indexing.indexing_duration_ms)} · Total{" "}
                      {formatDuration(activeRun.indexing.total_duration_ms)}
                    </p>
                  </div>
                )}
                {activeRun.batch_timings.length > 0 && (
                  <div className="mt-3 rounded-lg border border-zinc-800">
                    <table className="w-full border-collapse text-left text-xs">
                      <thead>
                        <tr className="border-b border-zinc-800 bg-zinc-950/80">
                          <th className="px-3 py-2 font-medium text-zinc-500">Batch</th>
                          <th className="px-3 py-2 font-medium text-zinc-500">Statements</th>
                          <th className="px-3 py-2 font-medium text-zinc-500">Time taken</th>
                        </tr>
                      </thead>
                      <tbody>
                        {activeRun.batch_timings.map((batch) => (
                          <tr
                            key={batch.batch_number}
                            className="border-b border-zinc-800/80 last:border-0"
                          >
                            <td className="px-3 py-2.5 font-mono text-zinc-300">
                              {batch.batch_number}
                            </td>
                            <td className="px-3 py-2.5 text-zinc-300">
                              {batch.statement_count}
                            </td>
                            <td className="px-3 py-2.5 text-zinc-200">
                              {formatDuration(batch.duration_ms)}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            )}

            {activeRun && (
              <div className="rounded-xl border border-zinc-800 bg-zinc-900/40 p-4">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <p className="text-[11px] font-medium uppercase tracking-wide text-zinc-500">
                      Comments
                    </p>
                    <p className="mt-1 text-sm text-zinc-400">
                      Save notes for this analysis run and revisit them later.
                    </p>
                  </div>
                  <span className="text-xs text-zinc-500">
                    {new Date(activeRun.created_at).toLocaleString()}
                  </span>
                </div>
                <textarea
                  value={commentDraft}
                  onChange={(e) => setCommentDraft(e.target.value)}
                  placeholder="Add a note about this analysis, the settings used, or what it was for..."
                  className="mt-3 min-h-24 w-full rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-2 text-sm text-zinc-100 outline-none placeholder:text-zinc-600 focus:border-zinc-700"
                />
                <div className="mt-3 flex justify-end">
                  <button
                    type="button"
                    disabled={commentSaving || commentDraft.trim().length === 0}
                    onClick={saveComment}
                    className="rounded-lg bg-zinc-100 px-3 py-2 text-sm font-medium text-zinc-950 hover:bg-white disabled:opacity-40"
                  >
                    {commentSaving ? "Saving note…" : "Save note"}
                  </button>
                </div>
                <div className="mt-4 space-y-2">
                  {activeRun.comments.length === 0 ? (
                    <p className="text-sm text-zinc-500">No notes saved for this analysis yet.</p>
                  ) : (
                    activeRun.comments.map((comment) => (
                      <div
                        key={comment.id}
                        className="rounded-lg border border-zinc-800 bg-black/20 px-3 py-2"
                      >
                        <div className="text-[11px] text-zinc-500">
                          {new Date(comment.created_at).toLocaleString()}
                        </div>
                        <p className="mt-1 whitespace-pre-wrap text-sm leading-relaxed text-zinc-300">
                          {comment.body}
                        </p>
                      </div>
                    ))
                  )}
                </div>
              </div>
            )}

            {results.results.length === 0 && results.utterances_total === 0 && (
              <div className="rounded-xl border border-amber-900/50 bg-amber-950/30 px-4 py-4 text-sm text-amber-100/90">
                No utterances were analyzed. Use a top-level{" "}
                <code className="font-mono text-amber-200">events</code> array
                (or <code className="font-mono">statements</code> /{" "}
                <code className="font-mono">transcript</code>), and ensure each
                item has a <code className="font-mono">text</code> field.
              </div>
            )}

            <div className="space-y-5">
              {results.results.map((r) => {
                const timeLabel = formatTimeRange(r.start_time, r.end_time);
                const verdict = r.contradiction
                  ? {
                      label: "Possible contradiction",
                      className:
                        "bg-amber-500/15 text-amber-300 ring-1 ring-amber-500/30",
                    }
                  : {
                      label: "No contradiction detected",
                      className:
                        "bg-emerald-500/10 text-emerald-300/90 ring-1 ring-emerald-500/20",
                    };

                return (
                  <article
                    key={`${r.statement_index}-${r.statement_text.slice(0, 32)}`}
                    className="overflow-hidden rounded-xl border border-zinc-800 bg-zinc-900/30"
                  >
                    <div className="border-b border-zinc-800/80 bg-zinc-900/60 px-4 py-3">
                      <div className="flex flex-wrap items-center gap-2">
                        <span
                          className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-xs font-medium ${verdict.className}`}
                        >
                          {verdict.label}
                        </span>
                        {r.insufficient_evidence && (
                          <span className="rounded-full bg-sky-500/15 px-2.5 py-0.5 text-xs font-medium text-sky-300 ring-1 ring-sky-500/25">
                            Limited evidence in case files
                          </span>
                        )}
                        <span className="ml-auto text-xs text-zinc-500">
                          Confidence {(r.confidence * 100).toFixed(0)}%
                        </span>
                      </div>
                      <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-zinc-500">
                        <span className="font-mono text-zinc-400">
                          #{r.statement_index}
                          {r.statement_id != null && r.statement_id !== ""
                            ? ` · id ${r.statement_id}`
                            : ""}
                        </span>
                        {r.speaker && (
                          <span className="text-zinc-400">
                            Speaker{" "}
                            <span className="text-zinc-200">{r.speaker}</span>
                          </span>
                        )}
                        {timeLabel && (
                          <span className="font-mono text-zinc-500">
                            {timeLabel}
                          </span>
                        )}
                        {r.sentence_class && (
                          <span className="rounded bg-zinc-800 px-1.5 py-0.5 text-zinc-400">
                            {r.sentence_class}
                          </span>
                        )}
                      </div>
                    </div>

                    <div className="space-y-4 px-4 py-4">
                      <div>
                        <p className="text-[11px] font-medium uppercase tracking-wide text-zinc-500">
                          Statement
                        </p>
                        <blockquote className="mt-1.5 border-l-2 border-emerald-600/50 pl-3 text-base leading-relaxed text-zinc-100">
                          {r.statement_text}
                        </blockquote>
                      </div>

                      <div>
                        <p className="text-[11px] font-medium uppercase tracking-wide text-zinc-500">
                          Analysis
                        </p>
                        <p className="mt-1.5 text-sm leading-relaxed text-zinc-300">
                          {r.explanation}
                        </p>
                      </div>

                      {r.conflicting_excerpts.length > 0 && (
                        <div>
                          <p className="text-[11px] font-medium uppercase tracking-wide text-zinc-500">
                            Citations (verbatim)
                          </p>
                          <div className="mt-2 overflow-x-auto rounded-lg border border-zinc-800">
                            <table className="w-full border-collapse text-left text-xs">
                              <thead>
                                <tr className="border-b border-zinc-800 bg-zinc-950/80">
                                  <th className="px-3 py-2 font-medium text-zinc-500">
                                    Evidence
                                  </th>
                                  <th className="px-3 py-2 font-medium text-zinc-500">
                                    File
                                  </th>
                                  <th className="px-3 py-2 font-medium text-zinc-500">
                                    From statement
                                  </th>
                                  <th className="px-3 py-2 font-medium text-zinc-500">
                                    From case file
                                  </th>
                                </tr>
                              </thead>
                              <tbody>
                                {r.conflicting_excerpts.map((ex, j) => (
                                  <tr
                                    key={j}
                                    className="border-b border-zinc-800/80 align-top last:border-0"
                                  >
                                    <td className="px-3 py-2.5 font-mono text-emerald-400/90">
                                      {ex.evidence_chunk_id}
                                    </td>
                                    <td className="px-3 py-2.5 text-zinc-300">
                                      {ex.source_filename}
                                    </td>
                                    <td className="px-3 py-2.5 text-zinc-200">
                                      {ex.statement_excerpt || "—"}
                                    </td>
                                    <td className="px-3 py-2.5 text-zinc-200">
                                      {ex.evidence_excerpt || "—"}
                                    </td>
                                  </tr>
                                ))}
                              </tbody>
                            </table>
                          </div>
                        </div>
                      )}

                      <details className="group">
                        <summary className="cursor-pointer list-none text-xs font-medium text-zinc-500 hover:text-zinc-400">
                          <span className="inline group-open:hidden">
                            Show retrieved evidence ({r.retrieved_evidence.length}{" "}
                            chunks)
                          </span>
                          <span className="hidden group-open:inline">
                            Hide retrieved evidence
                          </span>
                        </summary>
                        <ul className="mt-3 space-y-3">
                          {r.retrieved_evidence.map((ev) => (
                            <li
                              key={`${ev.chunk_id}-${ev.file_id}`}
                              className="rounded-lg border border-zinc-800/80 bg-black/20 p-3"
                            >
                              <div className="flex flex-wrap gap-2 text-[11px] text-zinc-500">
                                <span className="font-mono text-emerald-500/80">
                                  {ev.chunk_id}
                                </span>
                                <span className="text-zinc-400">
                                  {ev.filename}
                                </span>
                                <span>
                                  relevance {(ev.score * 100).toFixed(0)}%
                                </span>
                              </div>
                              <p className="mt-2 whitespace-pre-wrap text-xs leading-relaxed text-zinc-400">
                                {ev.text}
                              </p>
                            </li>
                          ))}
                        </ul>
                      </details>
                    </div>
                  </article>
                );
              })}
            </div>
          </section>
        )}

        {historyEnabled && (
          <section className="mt-10 space-y-4">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-medium uppercase tracking-wider text-zinc-500">
                4. Saved Analyses
              </h2>
              <button
                type="button"
                onClick={() => void loadHistory()}
                disabled={historyLoading}
                className="text-xs text-zinc-500 hover:text-zinc-300 disabled:opacity-40"
              >
                {historyLoading ? "Refreshing…" : "Refresh"}
              </button>
            </div>
            {savedRuns.length === 0 ? (
              <div className="rounded-lg border border-zinc-800 bg-zinc-900/30 px-4 py-3 text-sm text-zinc-500">
                No saved analyses yet.
              </div>
            ) : (
              <div className="space-y-3">
                {savedRuns.map((run) => {
                  const active = activeRun?.id === run.id;
                  return (
                    <button
                      key={run.id}
                      type="button"
                      onClick={() => void loadRun(run.id)}
                      className={`w-full rounded-xl border px-4 py-3 text-left transition ${
                        active
                          ? "border-emerald-600/50 bg-emerald-950/20"
                          : "border-zinc-800 bg-zinc-900/30 hover:border-zinc-700 hover:bg-zinc-900/50"
                      }`}
                    >
                      <div className="flex flex-wrap items-center gap-2 text-xs text-zinc-500">
                        <span className="font-mono text-zinc-300">{run.id.slice(0, 8)}</span>
                        <span>{new Date(run.created_at).toLocaleString()}</span>
                        <span>{run.model_name}</span>
                      </div>
                      <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-sm text-zinc-300">
                        <span>Checked {run.utterances_analyzed}</span>
                        <span>Flags {run.contradiction_count}</span>
                        <span>Limited evidence {run.insufficient_evidence_count}</span>
                        <span>Notes {run.comment_count}</span>
                      </div>
                      <div className="mt-2 text-xs text-zinc-500">
                        Batch {run.settings.batch_size} · Context {run.settings.context_window}
                        {run.settings.max_utterances != null
                          ? ` · Max ${run.settings.max_utterances}`
                          : " · Full transcript"}
                        {run.analysis_duration_ms != null
                          ? ` · Took ${formatDuration(run.analysis_duration_ms)}`
                          : ""}
                      </div>
                    </button>
                  );
                })}
              </div>
            )}
          </section>
        )}
      </div>
    </div>
  );
}

"""
Legal contradiction checker API: hearing statements vs case files in a vector store.
Run from this directory: uvicorn main:app --reload
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any, List, Optional, Union

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from openai import OpenAI
from pydantic import BaseModel
from sqlalchemy import select
from starlette.concurrency import run_in_threadpool

from analysis import analyze_statement_batch_against_store, wait_for_file_batch
from db import (
    AnalysisCommentRecord,
    AnalysisRunRecord,
    analysis_run_with_comments,
    get_database_url,
    init_db,
    session_scope,
)
from schemas import (
    AnalysisComment,
    AnalysisCommentCreate,
    AnalysisRunDetail,
    AnalysisRunSummary,
    AnalysisSettings,
    AnalyzeResponse,
    BatchTiming,
    HealthResponse,
    IndexingMetrics,
    StatementResult,
    TranscriptStatement,
    UploadFilesResponse,
)

API_TITLE = "CaseChecker Contradiction API"

load_dotenv(Path(__file__).resolve().parent / ".env")

logger = logging.getLogger("casechecker")
logger.setLevel(logging.INFO)

client: OpenAI = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
# Demo default: fast/cheap; override in .env for production quality (e.g. gpt-4.1).
MODEL = os.getenv("CASECHECKER_MODEL", "gpt-4o-mini")

# Last vector store from upload (in-memory). Override with CASECHECKER_VECTOR_STORE_ID.
_vector_store_id: Optional[str] = os.getenv("CASECHECKER_VECTOR_STORE_ID")
_vector_store_indexing: dict[str, IndexingMetrics] = {}


def _max_utterances_per_request() -> int:
    """MVP demo: default first 8 sentences so the client stays fast. Set to 0 for full transcript."""
    raw = os.getenv("CASECHECKER_MAX_UTTERANCES", "0").strip()
    if raw == "":
        return 8
    try:
        return max(0, int(raw))
    except ValueError:
        return 8


def _batch_size() -> int:
    """Grouped transcript analysis size for each model call."""
    raw = os.getenv("CASECHECKER_BATCH_SIZE", "10").strip()
    try:
        return max(1, min(20, int(raw or "6")))
    except ValueError:
        return 6


def _context_window() -> int:
    """How many prior non-empty statements to include as context."""
    raw = os.getenv("CASECHECKER_CONTEXT_WINDOW", "5").strip()
    try:
        return max(0, min(12, int(raw or "3")))
    except ValueError:
        return 3


def get_vector_store_id() -> Optional[str]:
    return _vector_store_id


def set_vector_store_id(vs_id: str) -> None:
    global _vector_store_id
    _vector_store_id = vs_id


def set_vector_store_indexing(vector_store_id: str, metrics: IndexingMetrics) -> None:
    _vector_store_indexing[vector_store_id] = metrics


def get_vector_store_indexing(vector_store_id: str) -> Optional[IndexingMetrics]:
    return _vector_store_indexing.get(vector_store_id)


def _analysis_settings() -> AnalysisSettings:
    cap = _max_utterances_per_request()
    return AnalysisSettings(
        model_name=MODEL,
        batch_size=_batch_size(),
        context_window=_context_window(),
        max_utterances=cap if cap > 0 else None,
    )


def _db_configured() -> bool:
    return bool(get_database_url())


def _require_db() -> None:
    if not _db_configured():
        raise HTTPException(
            status_code=503,
            detail="DATABASE_URL is not configured for analysis history.",
        )


def _summarize_results(results: List[StatementResult]) -> tuple[int, int]:
    contradictions = sum(1 for row in results if row.contradiction)
    insufficient = sum(1 for row in results if row.insufficient_evidence)
    return contradictions, insufficient


def _record_to_summary(record: AnalysisRunRecord) -> AnalysisRunSummary:
    return AnalysisRunSummary(
        id=record.id,
        created_at=record.created_at,
        vector_store_id=record.vector_store_id,
        model_name=record.model_name,
        utterances_total=record.utterances_total,
        utterances_analyzed=record.utterances_analyzed,
        contradiction_count=record.contradiction_count,
        insufficient_evidence_count=record.insufficient_evidence_count,
        comment_count=len(record.comments),
        analysis_duration_ms=record.analysis_duration_ms,
        settings=AnalysisSettings(
            model_name=record.model_name,
            batch_size=record.batch_size,
            context_window=record.context_window,
            max_utterances=record.max_utterances,
        ),
    )


def _record_to_detail(record: AnalysisRunRecord) -> AnalysisRunDetail:
    return AnalysisRunDetail(
        id=record.id,
        created_at=record.created_at,
        vector_store_id=record.vector_store_id,
        settings=AnalysisSettings(
            model_name=record.model_name,
            batch_size=record.batch_size,
            context_window=record.context_window,
            max_utterances=record.max_utterances,
        ),
        transcript=[TranscriptStatement.model_validate(x) for x in record.transcript_payload],
        results=[StatementResult.model_validate(x) for x in record.results_payload],
        utterances_total=record.utterances_total,
        utterances_analyzed=record.utterances_analyzed,
        capped=record.capped,
        contradiction_count=record.contradiction_count,
        insufficient_evidence_count=record.insufficient_evidence_count,
        analysis_duration_ms=record.analysis_duration_ms,
        indexing=(
            IndexingMetrics.model_validate(record.indexing_payload)
            if record.indexing_payload
            else None
        ),
        batch_timings=[
            BatchTiming.model_validate(item) for item in (record.batch_timings_payload or [])
        ],
        comments=[
            AnalysisComment(id=comment.id, body=comment.body, created_at=comment.created_at)
            for comment in record.comments
        ],
    )


def _save_analysis_run(
    *,
    statements: List[TranscriptStatement],
    response: AnalyzeResponse,
    batch_timings: List[BatchTiming],
) -> Optional[str]:
    if not _db_configured():
        return None
    contradictions, insufficient = _summarize_results(response.results)
    settings = _analysis_settings()
    with session_scope() as session:
        record = AnalysisRunRecord(
            vector_store_id=response.vector_store_id,
            model_name=settings.model_name,
            batch_size=settings.batch_size,
            context_window=settings.context_window,
            max_utterances=settings.max_utterances,
            utterances_total=response.utterances_total,
            utterances_analyzed=response.utterances_analyzed,
            capped=response.capped,
            contradiction_count=contradictions,
            insufficient_evidence_count=insufficient,
            analysis_duration_ms=response.analysis_duration_ms,
            indexing_payload=(
                get_vector_store_indexing(response.vector_store_id).model_dump(mode="json")
                if get_vector_store_indexing(response.vector_store_id)
                else None
            ),
            batch_timings_payload=[item.model_dump(mode="json") for item in batch_timings],
            transcript_payload=[entry.model_dump(mode="json", by_alias=True) for entry in statements],
            results_payload=[row.model_dump(mode="json") for row in response.results],
        )
        session.add(record)
        session.flush()
        return record.id


app = FastAPI(title=API_TITLE)


@app.on_event("startup")
async def startup() -> None:
    if init_db():
        logger.info("analysis history database initialized")
    else:
        logger.info("DATABASE_URL not configured; analysis history disabled")

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CASECHECKER_CORS_ORIGINS", "*").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def parse_transcript_payload(data: Any) -> List[TranscriptStatement]:
    if data is None:
        return []
    if isinstance(data, list):
        return [TranscriptStatement.model_validate(x) for x in data]
    if isinstance(data, dict):
        if "statements" in data:
            return [TranscriptStatement.model_validate(x) for x in data["statements"]]
        if "transcript" in data:
            return [TranscriptStatement.model_validate(x) for x in data["transcript"]]
        if "events" in data:
            return [TranscriptStatement.model_validate(x) for x in data["events"]]
        # Single utterance object
        if "text" in data or "statement" in data:
            return [TranscriptStatement.model_validate(data)]
        raise ValueError(
            "Transcript object must include 'events', 'statements', 'transcript', "
            "or a single object with 'text' / 'statement'."
        )
    raise ValueError("Transcript must be a JSON array or an object with an events/statements/transcript array.")


class AnalyzeTranscriptJsonBody(BaseModel):
    statements: Optional[List[TranscriptStatement]] = None
    transcript: Optional[List[TranscriptStatement]] = None
    events: Optional[List[TranscriptStatement]] = None

    def entries(self) -> List[TranscriptStatement]:
        if self.statements:
            return self.statements
        if self.transcript:
            return self.transcript
        if self.events:
            return self.events
        raise ValueError("Provide 'events', 'statements', or 'transcript' array.")


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    cap = _max_utterances_per_request()
    return HealthResponse(
        vector_store_configured=bool(get_vector_store_id()),
        max_utterances_per_request=cap if cap > 0 else None,
    )


@app.post("/upload-files/", response_model=UploadFilesResponse)
async def upload_files(files: List[UploadFile] = File(...)) -> UploadFilesResponse:
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")

    started = time.perf_counter()
    vs = client.vector_stores.create(name="casechecker-case-files")
    set_vector_store_id(vs.id)

    file_ids: List[str] = []
    for upload in files:
        content = await upload.read()
        if not content:
            continue
        uploaded = client.files.create(
            file=(upload.filename or "unnamed", content),
            purpose="assistants",
        )
        file_ids.append(uploaded.id)

    if not file_ids:
        raise HTTPException(status_code=400, detail="All uploaded files were empty.")

    upload_duration_ms = int((time.perf_counter() - started) * 1000)
    index_started = time.perf_counter()
    batch = client.vector_stores.file_batches.create(
        vector_store_id=vs.id,
        file_ids=file_ids,
    )
    wait_for_file_batch(client, vs.id, batch.id)
    indexing_duration_ms = int((time.perf_counter() - index_started) * 1000)
    total_duration_ms = int((time.perf_counter() - started) * 1000)
    set_vector_store_indexing(
        vs.id,
        IndexingMetrics(
            file_batch_id=batch.id,
            file_count=len(file_ids),
            upload_duration_ms=upload_duration_ms,
            indexing_duration_ms=indexing_duration_ms,
            total_duration_ms=total_duration_ms,
        ),
    )

    return UploadFilesResponse(
        vector_store_id=vs.id,
        file_batch_id=batch.id,
        file_count=len(file_ids),
        status="completed",
        upload_duration_ms=upload_duration_ms,
        indexing_duration_ms=indexing_duration_ms,
        total_duration_ms=total_duration_ms,
    )


def _prepare_pending(
    statements: List[TranscriptStatement],
) -> tuple[List[tuple[int, TranscriptStatement]], int, bool]:
    """Build list of (original_index, entry) for non-empty text; apply max-utterance cap."""
    pending = [(i, e) for i, e in enumerate(statements) if e.resolved_text().strip()]
    total_nonempty = len(pending)
    cap = _max_utterances_per_request()
    capped = bool(cap > 0 and total_nonempty > cap)
    if capped:
        pending = pending[:cap]
        logger.warning(
            "transcript has %s utterances; analyzing first %s only (CASECHECKER_MAX_UTTERANCES)",
            total_nonempty,
            cap,
        )
    return pending, total_nonempty, capped


def _pending_batches(
    pending: List[tuple[int, TranscriptStatement]],
) -> List[List[tuple[int, TranscriptStatement]]]:
    size = _batch_size()
    return [pending[i : i + size] for i in range(0, len(pending), size)]


def _run_analysis_sync(
    statements: List[TranscriptStatement], vs_id: str
) -> tuple[List[StatementResult], int, int, bool, int, List[BatchTiming]]:
    """Blocking OpenAI + retrieval work (runs in a thread pool).

    Returns (results, utterances_total_nonempty, utterances_analyzed, capped).
    """
    pending, total_nonempty, capped = _prepare_pending(statements)
    total = len(pending)
    logger.info(
        "analyze %s sentence(s) in batches of %s (vector_store %s…)",
        total,
        _batch_size(),
        vs_id[:12],
    )
    analysis_started = time.perf_counter()
    results: List[StatementResult] = []
    batch_timings: List[BatchTiming] = []
    for batch_num, batch in enumerate(_pending_batches(pending), start=1):
        logger.debug("batch %s size=%s", batch_num, len(batch))
        batch_started = time.perf_counter()
        rows = analyze_statement_batch_against_store(
            client,
            MODEL,
            vs_id,
            pending,
            batch,
            _context_window(),
        )
        results.extend(rows)
        batch_timings.append(
            BatchTiming(
                batch_number=batch_num,
                statement_count=len(batch),
                duration_ms=int((time.perf_counter() - batch_started) * 1000),
            )
        )
    logger.info("done: %s row(s)", len(results))
    return (
        results,
        total_nonempty,
        len(results),
        capped,
        int((time.perf_counter() - analysis_started) * 1000),
        batch_timings,
    )


async def _run_analysis(statements: List[TranscriptStatement]) -> AnalyzeResponse:
    vs_id = get_vector_store_id()
    if not vs_id:
        raise HTTPException(
            status_code=400,
            detail="No vector store configured. Upload case files first or set CASECHECKER_VECTOR_STORE_ID.",
        )
    results, total_in, analyzed, capped, analysis_duration_ms, batch_timings = await run_in_threadpool(
        _run_analysis_sync, statements, vs_id
    )
    response = AnalyzeResponse(
        vector_store_id=vs_id,
        results=results,
        utterances_total=total_in,
        utterances_analyzed=analyzed,
        capped=capped,
        analysis_duration_ms=analysis_duration_ms,
    )
    try:
        response.analysis_run_id = await run_in_threadpool(
            _save_analysis_run,
            statements=statements,
            response=response,
            batch_timings=batch_timings,
        )
    except Exception:
        logger.exception("failed to persist analysis run")
    return response


@app.post("/analyze-transcript/", response_model=AnalyzeResponse)
async def analyze_transcript(
    request: Request,
    file: Union[UploadFile, None] = File(None),
) -> AnalyzeResponse:
    """
    Analyze transcript: send either `multipart/form-data` with field `file` (JSON file)
    or `application/json` body `{ "statements": [ { "text": "...", "id": "optional" } ] }`.
    """
    ct = request.headers.get("content-type", "")

    if "application/json" in ct:
        body = await request.json()
        try:
            parsed = parse_transcript_payload(body)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        return await _run_analysis(parsed)

    if file is None:
        raise HTTPException(
            status_code=400,
            detail="For multipart requests, provide form field 'file' with transcript JSON.",
        )

    raw = await file.read()
    try:
        data = json.loads(raw.decode("utf-8"))
    except json.JSONDecodeError as e:
        raise HTTPException(status_code=400, detail=f"Invalid JSON: {e}") from e

    try:
        statements = parse_transcript_payload(data)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    return await _run_analysis(statements)


@app.post("/analyze-transcript-json", response_model=AnalyzeResponse)
async def analyze_transcript_json(body: AnalyzeTranscriptJsonBody) -> AnalyzeResponse:
    """Explicit JSON endpoint for programmatic clients."""
    try:
        statements = body.entries()
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return await _run_analysis(statements)


@app.post("/analyze-transcript-stream")
async def analyze_transcript_stream(request: Request) -> StreamingResponse:
    """
    Same input shapes as JSON analyze (`events` / `statements` / `transcript` / array),
    but streams **one NDJSON line per utterance** as each finishes so the client can
    render progress without waiting for the full transcript.

    Lines:
    - `{"type":"meta", ...}` first
    - `{"type":"result","progress":1,"total":N,"data":{...StatementResult...}}` per sentence
    - `{"type":"done"}` last
    - `{"type":"error","detail":"..."}` if something fails early
    """
    body = await request.json()

    try:
        statements = parse_transcript_payload(body)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    async def ndjson_chunks():
        vs_id = get_vector_store_id()
        if not vs_id:
            yield json.dumps(
                {
                    "type": "error",
                    "detail": "No vector store configured. Upload case files first or set CASECHECKER_VECTOR_STORE_ID.",
                }
            ) + "\n"
            return

        pending, total_nonempty, capped = _prepare_pending(statements)
        n = len(pending)
        yield json.dumps(
            {
                "type": "meta",
                "vector_store_id": vs_id,
                "utterances_total": total_nonempty,
                "utterances_to_process": n,
                "capped": capped,
            }
        ) + "\n"

        completed = 0
        all_rows: List[StatementResult] = []
        analysis_started = time.perf_counter()
        batch_timings: List[BatchTiming] = []
        batch_number = 0
        for batch in _pending_batches(pending):
            batch_number += 1
            batch_started = time.perf_counter()
            rows = await run_in_threadpool(
                analyze_statement_batch_against_store,
                client,
                MODEL,
                vs_id,
                pending,
                batch,
                _context_window(),
            )
            batch_timings.append(
                BatchTiming(
                    batch_number=batch_number,
                    statement_count=len(batch),
                    duration_ms=int((time.perf_counter() - batch_started) * 1000),
                )
            )
            all_rows.extend(rows)
            for row in rows:
                completed += 1
                yield json.dumps(
                    {
                        "type": "result",
                        "progress": completed,
                        "total": n,
                        "data": row.model_dump(mode="json"),
                    }
                ) + "\n"

        done_payload: dict[str, Any] = {"type": "done"}
        try:
            saved_id = await run_in_threadpool(
                _save_analysis_run,
                statements=statements,
                response=AnalyzeResponse(
                    vector_store_id=vs_id,
                    results=all_rows,
                    utterances_total=total_nonempty,
                    utterances_analyzed=len(all_rows),
                    capped=capped,
                    analysis_duration_ms=int((time.perf_counter() - analysis_started) * 1000),
                ),
                batch_timings=batch_timings,
            )
            if saved_id:
                done_payload["analysis_run_id"] = saved_id
        except Exception:
            logger.exception("failed to persist streamed analysis run")
        yield json.dumps(done_payload) + "\n"

    return StreamingResponse(
        ndjson_chunks(),
        media_type="application/x-ndjson",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/analysis-runs", response_model=List[AnalysisRunSummary])
async def list_analysis_runs(limit: int = 20) -> List[AnalysisRunSummary]:
    _require_db()
    safe_limit = max(1, min(100, limit))

    def _list() -> List[AnalysisRunSummary]:
        with session_scope() as session:
            stmt = (
                select(AnalysisRunRecord)
                .order_by(AnalysisRunRecord.created_at.desc())
                .limit(safe_limit)
            )
            rows = list(session.scalars(stmt))
            return [_record_to_summary(row) for row in rows]

    return await run_in_threadpool(_list)


@app.get("/analysis-runs/{run_id}", response_model=AnalysisRunDetail)
async def get_analysis_run(run_id: str) -> AnalysisRunDetail:
    _require_db()

    def _get() -> AnalysisRunDetail:
        with session_scope() as session:
            record = analysis_run_with_comments(session, run_id)
            if record is None:
                raise HTTPException(status_code=404, detail="Analysis run not found.")
            return _record_to_detail(record)

    return await run_in_threadpool(_get)


@app.post("/analysis-runs/{run_id}/comments", response_model=AnalysisComment)
async def add_analysis_comment(run_id: str, body: AnalysisCommentCreate) -> AnalysisComment:
    _require_db()

    def _create() -> AnalysisComment:
        with session_scope() as session:
            record = analysis_run_with_comments(session, run_id)
            if record is None:
                raise HTTPException(status_code=404, detail="Analysis run not found.")
            comment = AnalysisCommentRecord(analysis_run_id=run_id, body=body.body.strip())
            session.add(comment)
            session.flush()
            session.refresh(comment)
            return AnalysisComment(id=comment.id, body=comment.body, created_at=comment.created_at)

    return await run_in_threadpool(_create)

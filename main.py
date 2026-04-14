"""
Legal contradiction checker API: hearing statements vs case files in a vector store.
Run from this directory: uvicorn main:app --reload
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, List, Optional, Union

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from openai import OpenAI
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from analysis import analyze_statement_against_evidence, retrieve_evidence, wait_for_file_batch
from schemas import (
    AnalyzeResponse,
    HealthResponse,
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


def _max_utterances_per_request() -> int:
    """MVP demo: default first 8 sentences so the client stays fast. Set to 0 for full transcript."""
    raw = os.getenv("CASECHECKER_MAX_UTTERANCES", "0").strip()
    if raw == "":
        return 8
    try:
        return max(0, int(raw))
    except ValueError:
        return 8


def get_vector_store_id() -> Optional[str]:
    return _vector_store_id


def set_vector_store_id(vs_id: str) -> None:
    global _vector_store_id
    _vector_store_id = vs_id


app = FastAPI(title=API_TITLE)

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

    batch = client.vector_stores.file_batches.create(
        vector_store_id=vs.id,
        file_ids=file_ids,
    )
    wait_for_file_batch(client, vs.id, batch.id)

    return UploadFilesResponse(
        vector_store_id=vs.id,
        file_batch_id=batch.id,
        file_count=len(file_ids),
        status="completed",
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


def _analyze_one_utterance(
    transcript_index: int,
    entry: TranscriptStatement,
    vs_id: str,
) -> StatementResult:
    """One sentence: retrieve similar chunks, then ask the model for contradiction vs evidence only."""
    text = entry.resolved_text()
    evidence = retrieve_evidence(client, vs_id, text)
    analysis = analyze_statement_against_evidence(client, MODEL, text, evidence)
    return StatementResult(
        statement_index=transcript_index,
        statement_id=entry.resolved_id(),
        statement_text=text,
        speaker=entry.speaker,
        start_time=entry.start_time,
        end_time=entry.end_time,
        sentence_class=entry.sentence_class,
        contradiction=analysis.contradiction,
        confidence=analysis.confidence,
        explanation=analysis.explanation,
        insufficient_evidence=analysis.insufficient_evidence,
        conflicting_excerpts=analysis.conflicting_excerpts,
        retrieved_evidence=evidence,
    )


def _run_analysis_sync(
    statements: List[TranscriptStatement], vs_id: str
) -> tuple[List[StatementResult], int, int, bool]:
    """Blocking OpenAI + retrieval work (runs in a thread pool).

    Returns (results, utterances_total_nonempty, utterances_analyzed, capped).
    """
    pending, total_nonempty, capped = _prepare_pending(statements)
    total = len(pending)
    logger.info(
        "analyze %s sentence(s) (vector_store %s…)",
        total,
        vs_id[:12],
    )
    results: List[StatementResult] = []
    for num, (i, entry) in enumerate(pending, start=1):
        logger.debug("sentence %s/%s idx=%s", num, total, i)
        results.append(_analyze_one_utterance(i, entry, vs_id))
    logger.info("done: %s row(s)", len(results))
    return results, total_nonempty, len(results), capped


async def _run_analysis(statements: List[TranscriptStatement]) -> AnalyzeResponse:
    vs_id = get_vector_store_id()
    if not vs_id:
        raise HTTPException(
            status_code=400,
            detail="No vector store configured. Upload case files first or set CASECHECKER_VECTOR_STORE_ID.",
        )
    results, total_in, analyzed, capped = await run_in_threadpool(
        _run_analysis_sync, statements, vs_id
    )
    return AnalyzeResponse(
        vector_store_id=vs_id,
        results=results,
        utterances_total=total_in,
        utterances_analyzed=analyzed,
        capped=capped,
    )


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

        for num, (i, entry) in enumerate(pending, start=1):
            row = await run_in_threadpool(_analyze_one_utterance, i, entry, vs_id)
            yield json.dumps(
                {
                    "type": "result",
                    "progress": num,
                    "total": n,
                    "data": row.model_dump(mode="json"),
                }
            ) + "\n"

        yield json.dumps({"type": "done"}) + "\n"

    return StreamingResponse(
        ndjson_chunks(),
        media_type="application/x-ndjson",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )

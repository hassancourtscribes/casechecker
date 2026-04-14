"""Batch contradiction analysis via OpenAI Responses API + file search."""

from __future__ import annotations

import json
import os
import re
import time
import unicodedata
from pathlib import Path
from typing import List, Sequence

from openai import OpenAI

from schemas import (
    BatchAnalysisOutput,
    BatchConflictingExcerpt,
    BatchStatementAnalysis,
    ConflictingExcerpt,
    EvidenceChunk,
    StatementResult,
    TranscriptStatement,
)

# Fewer chunks = faster retrieval + smaller prompts for MVP (override with CASECHECKER_TOP_K).
try:
    TOP_K = max(1, min(12, int(os.getenv("CASECHECKER_TOP_K", "4"))))
except ValueError:
    TOP_K = 4
FILE_BATCH_POLL_INTERVAL = 2.0
FILE_BATCH_TIMEOUT = 600

BATCH_SYSTEM_INSTRUCTIONS = """You are a conservative legal evidence assistant for audit use.

Rules (must follow):
1. Use transcript context ONLY to understand what the current target statement refers to. Never treat transcript context as evidence.
2. Use the file_search tool against the attached vector store to inspect the case files. Do not rely on outside knowledge.
3. Report contradiction=true ONLY if the target statement (or a clear part of it) cannot simultaneously be true with the cited case-file excerpts — direct logical or factual conflict, not mere omission or different emphasis.
4. If evidence is missing, ambiguous, off-topic, or only weakly related, set insufficient_evidence=true and contradiction=false.
5. Copy excerpts character-for-character from the target statement and from the retrieved file-search text (line breaks may appear as spaces).
6. statement_excerpt MUST come from the target statement only, never from prior-context lines.
7. retrieved_evidence should list the strongest evidence excerpts you relied on for that statement, even when contradiction=false.
8. confidence must reflect how clear and direct the conflict is: use low values unless the conflict is explicit in the cited text.
9. Return exactly one result object for every target statement in the batch."""

BATCH_ANALYSIS_JSON_SCHEMA: dict = {
    "name": "batch_statement_analysis",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "results": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "statement_index": {"type": "integer"},
                        "contradiction": {"type": "boolean"},
                        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                        "explanation": {"type": "string"},
                        "insufficient_evidence": {"type": "boolean"},
                        "conflicting_excerpts": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "statement_excerpt": {"type": "string"},
                                    "evidence_excerpt": {"type": "string"},
                                    "source_filename": {"type": "string"},
                                },
                                "required": [
                                    "statement_excerpt",
                                    "evidence_excerpt",
                                    "source_filename",
                                ],
                                "additionalProperties": False,
                            },
                        },
                        "retrieved_evidence": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "evidence_excerpt": {"type": "string"},
                                    "source_filename": {"type": "string"},
                                },
                                "required": [
                                    "evidence_excerpt",
                                    "source_filename",
                                ],
                                "additionalProperties": False,
                            },
                        },
                    },
                    "required": [
                        "statement_index",
                        "contradiction",
                        "confidence",
                        "explanation",
                        "insufficient_evidence",
                        "conflicting_excerpts",
                        "retrieved_evidence",
                    ],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["results"],
        "additionalProperties": False,
    },
}


def _normalize_for_citation(s: str) -> str:
    """Normalize so model quotes still match OCR/PDF chunk text."""
    s = unicodedata.normalize("NFKC", s)
    s = s.replace("\u200b", "").replace("\ufeff", "")
    for a, b in (
        ("\u2019", "'"),
        ("\u2018", "'"),
        ("\u201c", '"'),
        ("\u201d", '"'),
        ("\u2013", "-"),
        ("\u2014", "-"),
        ("\u00a0", " "),
    ):
        s = s.replace(a, b)
    s = re.sub(r"\s+", " ", s.strip())
    return s


def _excerpt_in_text(excerpt: str, full_text: str) -> bool:
    """True if excerpt appears in full_text after tolerant normalization."""
    if not excerpt.strip():
        return True
    if excerpt in full_text:
        return True
    if excerpt.lower() in full_text.lower():
        return True
    return _normalize_for_citation(excerpt) in _normalize_for_citation(full_text)


def _filename_matches(a: str, b: str) -> bool:
    return Path(a.strip()).name.lower() == Path(b.strip()).name.lower()


def wait_for_file_batch(client: OpenAI, vector_store_id: str, batch_id: str) -> None:
    deadline = time.time() + FILE_BATCH_TIMEOUT
    while time.time() < deadline:
        batch = client.vector_stores.file_batches.retrieve(
            batch_id,
            vector_store_id=vector_store_id,
        )
        if batch.status == "completed":
            return
        if batch.status in ("failed", "cancelled"):
            detail = ""
            if batch.file_counts:
                detail = str(batch.file_counts)
            raise RuntimeError(f"Vector store file batch status={batch.status} {detail}".strip())
        time.sleep(FILE_BATCH_POLL_INTERVAL)
    raise TimeoutError("Timed out waiting for vector store indexing to complete.")


def _extract_response_text(response) -> str:
    for item in response.output:
        if getattr(item, "type", None) != "message":
            continue
        for part in item.content:
            if getattr(part, "type", None) == "output_text":
                return part.text
            if hasattr(part, "text"):
                return part.text
    raise ValueError("No output_text in model response")


def _parse_batch_analysis_json(text: str) -> BatchAnalysisOutput:
    text = text.strip()
    try:
        data = json.loads(text)
        return BatchAnalysisOutput.model_validate(data)
    except json.JSONDecodeError:
        m = re.search(r"\{[\s\S]*\}", text)
        if m:
            return BatchAnalysisOutput.model_validate_json(m.group(0))
        raise


def _extract_file_search_chunks(response) -> List[EvidenceChunk]:
    chunks: List[EvidenceChunk] = []
    seen: set[tuple[str, str, str]] = set()
    for item in getattr(response, "output", []):
        if getattr(item, "type", None) != "file_search_call":
            continue
        for result in getattr(item, "results", []) or []:
            text = (getattr(result, "text", None) or "").strip()
            if not text:
                continue
            file_id = getattr(result, "file_id", None) or ""
            filename = getattr(result, "filename", None) or file_id or "unknown"
            key = (file_id, filename, _normalize_for_citation(text))
            if key in seen:
                continue
            seen.add(key)
            chunks.append(
                EvidenceChunk(
                    chunk_id=f"R{len(chunks)}",
                    file_id=file_id,
                    filename=filename,
                    score=float(getattr(result, "score", None) or 0.0),
                    text=text,
                )
            )
    return chunks


def _build_batch_prompt(
    all_pending: Sequence[tuple[int, TranscriptStatement]],
    batch: Sequence[tuple[int, TranscriptStatement]],
    context_window: int,
) -> str:
    positions = {statement_index: i for i, (statement_index, _) in enumerate(all_pending)}
    payload = []
    for statement_index, entry in batch:
        position = positions[statement_index]
        prior = all_pending[max(0, position - context_window) : position] if context_window > 0 else []
        payload.append(
            {
                "statement_index": statement_index,
                "statement_id": entry.resolved_id(),
                "speaker": entry.speaker,
                "target_statement": entry.resolved_text(),
                "recent_context": [
                    {
                        "statement_index": prev_index,
                        "speaker": prev_entry.speaker,
                        "text": prev_entry.resolved_text(),
                    }
                    for prev_index, prev_entry in prior
                ],
            }
        )
    return (
        "Analyze each target statement separately.\n"
        "Transcript context is only for understanding the target statement; it is NOT evidence.\n"
        "Use the attached case-file vector store through file_search.\n"
        "Return one result per target statement.\n\n"
        f"Targets:\n{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )


def _match_evidence_reference(
    source_filename: str,
    evidence_excerpt: str,
    evidence: Sequence[EvidenceChunk],
) -> EvidenceChunk | None:
    excerpt = evidence_excerpt.strip()
    filename = source_filename.strip()
    filename_matches = [chunk for chunk in evidence if filename and _filename_matches(filename, chunk.filename)]

    if excerpt:
        for pool in (filename_matches, evidence):
            for chunk in pool:
                if _excerpt_in_text(excerpt, chunk.text):
                    return chunk

    if len(filename_matches) == 1:
        return filename_matches[0]
    if filename_matches:
        return max(filename_matches, key=lambda chunk: chunk.score)
    return None


def _localize_evidence(
    evidence: Sequence[EvidenceChunk],
    conflicts: Sequence[tuple[BatchConflictingExcerpt, EvidenceChunk]],
) -> tuple[List[EvidenceChunk], List[ConflictingExcerpt]]:
    localized_evidence: List[EvidenceChunk] = []
    chunk_ids: dict[str, str] = {}
    for idx, chunk in enumerate(evidence):
        local_id = f"E{idx}"
        chunk_ids[chunk.chunk_id] = local_id
        localized_evidence.append(chunk.model_copy(update={"chunk_id": local_id}))

    localized_conflicts = [
        ConflictingExcerpt(
            statement_excerpt=excerpt.statement_excerpt,
            evidence_chunk_id=chunk_ids[chunk.chunk_id],
            evidence_excerpt=excerpt.evidence_excerpt,
            source_filename=excerpt.source_filename,
        )
        for excerpt, chunk in conflicts
    ]
    return localized_evidence, localized_conflicts


def _default_statement_result(
    statement_index: int,
    entry: TranscriptStatement,
    explanation: str,
) -> StatementResult:
    return StatementResult(
        statement_index=statement_index,
        statement_id=entry.resolved_id(),
        statement_text=entry.resolved_text(),
        speaker=entry.speaker,
        start_time=entry.start_time,
        end_time=entry.end_time,
        sentence_class=entry.sentence_class,
        contradiction=False,
        confidence=0.0,
        explanation=explanation,
        insufficient_evidence=True,
        conflicting_excerpts=[],
        retrieved_evidence=[],
    )


def _finalize_statement_result(
    row: BatchStatementAnalysis,
    entry: TranscriptStatement,
    batch_evidence: Sequence[EvidenceChunk],
) -> StatementResult:
    matched_evidence: List[EvidenceChunk] = []
    matched_ids: set[str] = set()
    matched_conflicts: List[tuple[BatchConflictingExcerpt, EvidenceChunk]] = []

    for ref in row.retrieved_evidence:
        chunk = _match_evidence_reference(ref.source_filename, ref.evidence_excerpt, batch_evidence)
        if chunk and chunk.chunk_id not in matched_ids:
            matched_ids.add(chunk.chunk_id)
            matched_evidence.append(chunk)

    invalid_reason = ""
    for excerpt in row.conflicting_excerpts:
        if excerpt.statement_excerpt.strip() and not _excerpt_in_text(excerpt.statement_excerpt, entry.resolved_text()):
            invalid_reason = "statement_excerpt does not match the target statement closely enough"
            break
        chunk = _match_evidence_reference(excerpt.source_filename, excerpt.evidence_excerpt, batch_evidence)
        if not chunk:
            invalid_reason = "evidence_excerpt does not match any retrieved file-search result"
            break
        if excerpt.evidence_excerpt.strip() and not _excerpt_in_text(excerpt.evidence_excerpt, chunk.text):
            invalid_reason = "evidence_excerpt does not match the retrieved chunk text closely enough"
            break
        if excerpt.source_filename.strip() and not _filename_matches(excerpt.source_filename, chunk.filename):
            invalid_reason = "source_filename does not match the retrieved chunk filename"
            break
        matched_conflicts.append((excerpt, chunk))
        if chunk.chunk_id not in matched_ids:
            matched_ids.add(chunk.chunk_id)
            matched_evidence.append(chunk)

    localized_evidence, localized_conflicts = _localize_evidence(matched_evidence, matched_conflicts)

    contradiction = row.contradiction
    insufficient_evidence = row.insufficient_evidence
    confidence = row.confidence
    explanation = row.explanation

    if contradiction and (not matched_conflicts or invalid_reason):
        contradiction = False
        insufficient_evidence = True
        confidence = min(confidence, 0.35)
        explanation = (
            f"{row.explanation} "
            f"[Auto-verification: {invalid_reason or 'no verified conflicting excerpts'}. "
            "Contradiction not confirmed until quotes match retrieved text exactly.]"
        )
        localized_conflicts = []

    return StatementResult(
        statement_index=row.statement_index,
        statement_id=entry.resolved_id(),
        statement_text=entry.resolved_text(),
        speaker=entry.speaker,
        start_time=entry.start_time,
        end_time=entry.end_time,
        sentence_class=entry.sentence_class,
        contradiction=contradiction,
        confidence=confidence,
        explanation=explanation,
        insufficient_evidence=insufficient_evidence,
        conflicting_excerpts=localized_conflicts,
        retrieved_evidence=localized_evidence,
    )


def analyze_statement_batch_against_store(
    client: OpenAI,
    model: str,
    vector_store_id: str,
    all_pending: Sequence[tuple[int, TranscriptStatement]],
    batch: Sequence[tuple[int, TranscriptStatement]],
    context_window: int,
    top_k: int = TOP_K,
) -> List[StatementResult]:
    if not batch:
        return []

    response = client.responses.create(
        model=model,
        instructions=BATCH_SYSTEM_INSTRUCTIONS,
        input=_build_batch_prompt(all_pending, batch, context_window),
        tools=[
            {
                "type": "file_search",
                "vector_store_ids": [vector_store_id],
                "max_num_results": max(top_k, min(50, top_k * len(batch))),
            }
        ],
        include=["file_search_call.results"],
        text={
            "format": {
                "type": "json_schema",
                **BATCH_ANALYSIS_JSON_SCHEMA,
            }
        },
    )

    parsed = _parse_batch_analysis_json(_extract_response_text(response))
    batch_evidence = _extract_file_search_chunks(response)
    rows_by_index = {row.statement_index: row for row in parsed.results}

    results: List[StatementResult] = []
    for statement_index, entry in batch:
        row = rows_by_index.get(statement_index)
        if row is None:
            results.append(
                _default_statement_result(
                    statement_index,
                    entry,
                    "The batch response did not include a result for this statement.",
                )
            )
            continue
        if not batch_evidence:
            results.append(
                _default_statement_result(
                    statement_index,
                    entry,
                    "No file-search evidence was returned from the vector store for this batch.",
                )
            )
            continue
        results.append(_finalize_statement_result(row, entry, batch_evidence))
    return results

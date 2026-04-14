"""Vector retrieval and contradiction analysis via OpenAI Responses API."""

from __future__ import annotations

import json
import os
import re
import time
import unicodedata
from pathlib import Path
from typing import List, Tuple

from openai import OpenAI

from schemas import ContradictionAnalysis, EvidenceChunk

# Fewer chunks = faster retrieval + smaller prompts for MVP (override with CASECHECKER_TOP_K).
try:
    TOP_K = max(1, min(12, int(os.getenv("CASECHECKER_TOP_K", "4"))))
except ValueError:
    TOP_K = 4
FILE_BATCH_POLL_INTERVAL = 2.0
FILE_BATCH_TIMEOUT = 600

SYSTEM_INSTRUCTIONS = """You are a conservative legal evidence assistant for audit use.

Rules (must follow):
1. Use ONLY the numbered evidence chunks provided in the user message. Do not rely on outside knowledge.
2. Report contradiction=true ONLY if the hearing statement (or a clear part of it) cannot simultaneously be true with the cited evidence excerpts — i.e. direct logical or factual conflict, not mere omission or different emphasis.
3. If evidence is missing, ambiguous, off-topic, or only weakly related, set insufficient_evidence=true and contradiction=false.
4. Copy excerpts character-for-character from the statement and from the evidence chunk (same words; line breaks in the chunk may appear as spaces in your excerpt).
5. evidence_chunk_id MUST be one of the chunk ids shown (e.g. E0, E1).
6. confidence must reflect how clear and direct the conflict is: use low values unless the conflict is explicit in the cited text.
7. When contradiction=false, conflicting_excerpts should be an empty array."""

# JSON Schema for Responses API structured output (strict)
CONTRADICTION_JSON_SCHEMA: dict = {
    "name": "contradiction_analysis",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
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
                        "evidence_chunk_id": {"type": "string"},
                        "evidence_excerpt": {"type": "string"},
                        "source_filename": {"type": "string"},
                    },
                    "required": [
                        "statement_excerpt",
                        "evidence_chunk_id",
                        "evidence_excerpt",
                        "source_filename",
                    ],
                    "additionalProperties": False,
                },
            },
        },
        "required": [
            "contradiction",
            "confidence",
            "explanation",
            "insufficient_evidence",
            "conflicting_excerpts",
        ],
        "additionalProperties": False,
    },
}


def _normalize_for_citation(s: str) -> str:
    """Normalize so model quotes still match PDF/OCR chunk text (whitespace, unicode quotes)."""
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
    """True if excerpt appears in full_text (raw, case-insensitive, or whitespace-normalized)."""
    if not excerpt.strip():
        return True
    if excerpt in full_text:
        return True
    if excerpt.lower() in full_text.lower():
        return True
    ne = _normalize_for_citation(excerpt)
    nf = _normalize_for_citation(full_text)
    return ne in nf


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


def retrieve_evidence(
    client: OpenAI,
    vector_store_id: str,
    query: str,
    top_k: int = TOP_K,
) -> List[EvidenceChunk]:
    page = client.vector_stores.search(
        vector_store_id=vector_store_id,
        query=query,
        max_num_results=top_k,
    )
    chunks: List[EvidenceChunk] = []
    for i, row in enumerate(page.data):
        parts = []
        for block in row.content:
            if getattr(block, "type", None) == "text" or hasattr(block, "text"):
                parts.append(block.text)
        text = "\n".join(parts).strip()
        cid = f"E{i}"
        chunks.append(
            EvidenceChunk(
                chunk_id=cid,
                file_id=row.file_id,
                filename=row.filename,
                score=float(row.score),
                text=text,
            )
        )
    return chunks


def _extract_response_text(response) -> str:
    for item in response.output:
        if getattr(item, "type", None) == "message":
            for part in item.content:
                if getattr(part, "type", None) == "output_text":
                    return part.text
                if hasattr(part, "text"):
                    return part.text
    raise ValueError("No output_text in model response")


def _parse_analysis_json(text: str) -> ContradictionAnalysis:
    text = text.strip()
    try:
        data = json.loads(text)
        return ContradictionAnalysis.model_validate(data)
    except json.JSONDecodeError:
        m = re.search(r"\{[\s\S]*\}", text)
        if m:
            return ContradictionAnalysis.model_validate_json(m.group(0))
        raise


def _verify_excerpts(
    statement: str,
    evidence: List[EvidenceChunk],
    parsed: ContradictionAnalysis,
) -> Tuple[bool, str]:
    """Ensure citations are verbatim substrings of the statement or evidence chunks."""
    if parsed.contradiction:
        if not parsed.conflicting_excerpts:
            return False, "contradiction=true requires at least one conflicting_excerpt"
        if not any(ex.evidence_excerpt.strip() for ex in parsed.conflicting_excerpts):
            return False, "contradiction=true requires non-empty evidence_excerpt"

    if not parsed.conflicting_excerpts:
        return True, ""

    emap = {e.chunk_id: e for e in evidence}
    st = statement

    for ex in parsed.conflicting_excerpts:
        if ex.statement_excerpt.strip():
            if not _excerpt_in_text(ex.statement_excerpt, st):
                return False, "statement_excerpt does not match the hearing statement closely enough"

        ch = emap.get(ex.evidence_chunk_id)
        if not ch:
            return False, f"unknown evidence_chunk_id {ex.evidence_chunk_id!r}"

        ee = ex.evidence_excerpt
        if ee.strip() and not _excerpt_in_text(ee, ch.text):
            return False, "evidence_excerpt does not match the cited chunk text closely enough"

        if ex.source_filename.strip():
            a = Path(ex.source_filename.strip()).name.lower()
            b = Path(ch.filename.strip()).name.lower()
            if a != b:
                return False, "source_filename does not match the chunk's filename"

    return True, ""


def analyze_statement_against_evidence(
    client: OpenAI,
    model: str,
    statement: str,
    evidence: List[EvidenceChunk],
) -> ContradictionAnalysis:
    if not evidence:
        return ContradictionAnalysis(
            contradiction=False,
            confidence=0.0,
            explanation="No retrieved evidence chunks; cannot compare.",
            insufficient_evidence=True,
            conflicting_excerpts=[],
        )

    lines = []
    for e in evidence:
        lines.append(
            f"[{e.chunk_id}] file={e.filename!r} file_id={e.file_id} score={e.score:.4f}\n{e.text}"
        )
    evidence_block = "\n\n".join(lines)

    user_prompt = f"""Hearing statement (evaluate this only against the evidence below):

\"\"\"{statement}\"\"\"

Retrieved evidence chunks (use ONLY these; cite by chunk id like E0, E1):

{evidence_block}

Return JSON matching the schema. If the statement is compatible with the evidence or the evidence does not address it clearly, contradiction=false and insufficient_evidence=true or false as appropriate."""

    response = client.responses.create(
        model=model,
        instructions=SYSTEM_INSTRUCTIONS,
        input=user_prompt,
        text={
            "format": {
                "type": "json_schema",
                **CONTRADICTION_JSON_SCHEMA,
            }
        },
    )
    raw = _extract_response_text(response)
    parsed = _parse_analysis_json(raw)

    valid_ids = {e.chunk_id for e in evidence}
    for ex in list(parsed.conflicting_excerpts):
        if ex.evidence_chunk_id not in valid_ids:
            return ContradictionAnalysis(
                contradiction=False,
                confidence=min(parsed.confidence, 0.35),
                explanation=parsed.explanation
                + " (Model cited an unknown chunk id; treating as no contradiction.)",
                insufficient_evidence=True,
                conflicting_excerpts=[],
            )

    ok, reason = _verify_excerpts(statement, evidence, parsed)
    if parsed.contradiction and not ok:
        return ContradictionAnalysis(
            contradiction=False,
            confidence=min(parsed.confidence, 0.35),
            explanation=(
                f"{parsed.explanation} "
                f"[Auto-verification: {reason}. "
                f"Contradiction not confirmed until quotes match retrieved text exactly.]"
            ),
            insufficient_evidence=True,
            conflicting_excerpts=[],
        )

    return parsed

from __future__ import annotations

from difflib import SequenceMatcher

try:
    from rapidfuzz import fuzz
except ModuleNotFoundError:  # pragma: no cover - exercised only without project deps
    fuzz = None  # type: ignore[assignment]

from idextract.schemas.result import OCRLine
from idextract.semantics.embedding_cache import DEFAULT_EMBEDDING_CACHE
from idextract.semantics.encoder import SemanticEncoder, cosine_similarity
from idextract.semantics.ontology import ONTOLOGY


def classify_label(text: str) -> tuple[str | None, float]:
    normalized = text.lower().replace(":", " ").strip()
    best_field: str | None = None
    best_score = 0.0
    for field_id, field in ONTOLOGY.items():
        for description in field.descriptions:
            if fuzz is None:
                score = SequenceMatcher(None, normalized, description).ratio()
            else:
                score = fuzz.token_set_ratio(normalized, description) / 100.0
            if score > best_score:
                best_field = field_id
                best_score = score
    semantic_field, semantic_score = _classify_with_cached_embeddings(normalized)
    if semantic_score > best_score:
        best_field = semantic_field
        best_score = semantic_score
    return (best_field, best_score) if best_score >= 0.72 else (None, best_score)


def _classify_with_cached_embeddings(text: str) -> tuple[str | None, float]:
    DEFAULT_EMBEDDING_CACHE.load()
    encoded = SemanticEncoder().encode([text])
    if not encoded:
        return None, 0.0
    query = encoded[0]
    best_field: str | None = None
    best_score = 0.0
    for field_id, vector in DEFAULT_EMBEDDING_CACHE.field_vectors.items():
        score = cosine_similarity(query, vector)
        if score > best_score:
            best_field = field_id
            best_score = score
    return best_field, best_score


def label_candidates(lines: list[OCRLine]) -> list[tuple[OCRLine, str, float]]:
    candidates: list[tuple[OCRLine, str, float]] = []
    for line in lines:
        field_id, score = classify_label(line.text)
        if field_id:
            candidates.append((line, field_id, score))
    return candidates

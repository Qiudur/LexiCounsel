from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class SearchHit:
    text: str
    score: float
    sources: tuple[str, ...]


def reciprocal_rank_fusion(
    rankings: dict[str, Sequence[str]], *, limit: int = 10, rank_constant: int = 60
) -> list[SearchHit]:
    """Fuse ranked text lists using Reciprocal Rank Fusion."""
    if limit < 1:
        raise ValueError("limit must be positive")
    if rank_constant < 0:
        raise ValueError("rank_constant must be non-negative")

    scores: dict[str, float] = {}
    sources: dict[str, set[str]] = {}
    for source, documents in rankings.items():
        seen: set[str] = set()
        for rank, document in enumerate(documents, start=1):
            text = document.strip()
            if not text or text in seen:
                continue
            seen.add(text)
            scores[text] = scores.get(text, 0.0) + 1.0 / (rank_constant + rank)
            sources.setdefault(text, set()).add(source)

    ordered = sorted(scores, key=lambda text: (-scores[text], text))[:limit]
    return [
        SearchHit(text=text, score=scores[text], sources=tuple(sorted(sources[text])))
        for text in ordered
    ]


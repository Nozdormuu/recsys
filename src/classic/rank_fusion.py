"""Объединение ранжирований разных моделей (Reciprocal Rank Fusion)."""
from __future__ import annotations

from collections.abc import Iterable


def rrf_fuse(
    rankings: Iterable[list[tuple[int, float]]] | Iterable[list[int]],
    n: int = 10,
    k: float = 60.0,
    weights: list[float] | None = None,
) -> list[tuple[int, float]]:
    """RRF: score(item) = Σ w_m / (k + rank_m(item)).

    Принимает как списки ``(item, score)``, так и просто списки item_id.
    Возвращает top-n ``(item, fused_score)`` по убыванию.
    """
    fused: dict[int, float] = {}
    rankings = list(rankings)
    weights = weights or [1.0] * len(rankings)
    for w, ranking in zip(weights, rankings):
        for rank, entry in enumerate(ranking, start=1):
            item = int(entry[0] if isinstance(entry, tuple) else entry)
            fused[item] = fused.get(item, 0.0) + float(w) / (k + rank)
    ranked = sorted(fused.items(), key=lambda kv: -kv[1])[:n]
    return [(item, score) for item, score in ranked]

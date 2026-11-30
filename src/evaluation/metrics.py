"""Общий набор метрик рекомендаций для A1/A2/A3 и baseline/ablation."""
from __future__ import annotations

import numpy as np


def _hits(recs: list[int], target: set[int], n: int) -> np.ndarray:
    top = recs[:n]
    return np.array([1 if i in target else 0 for i in top], dtype=np.int8)


def precision_at_n(recs: dict[int, list[int]], targets: dict[int, set[int]], users, n: int) -> float:
    vals = []
    for u in users:
        t = targets.get(u, set())
        if not t:
            continue
        top = recs.get(u, [])[:n]
        vals.append(sum(1 for i in top if i in t) / max(len(top), 1))
    return float(np.mean(vals)) if vals else 0.0


def recall_at_n(recs: dict[int, list[int]], targets: dict[int, set[int]], users, n: int) -> float:
    vals = []
    for u in users:
        t = targets.get(u, set())
        if not t:
            continue
        vals.append(len(set(recs.get(u, [])[:n]) & t) / len(t))
    return float(np.mean(vals)) if vals else 0.0


def map_at_n(recs: dict[int, list[int]], targets: dict[int, set[int]], users, n: int) -> float:
    vals = []
    for u in users:
        t = targets.get(u, set())
        if not t:
            continue
        hits = _hits(recs.get(u, []), t, n)
        if hits.sum() == 0:
            vals.append(0.0)
            continue
        cum = np.cumsum(hits)
        prec = cum / (np.arange(len(hits)) + 1)
        ap = float((prec * hits).sum() / min(len(t), n))
        vals.append(ap)
    return float(np.mean(vals)) if vals else 0.0


def hit_rate_at_n(recs: dict[int, list[int]], targets: dict[int, set[int]], users, n: int) -> float:
    vals = [1.0 if set(recs.get(u, [])[:n]) & targets.get(u, set()) else 0.0 for u in users if targets.get(u)]
    return float(np.mean(vals)) if vals else 0.0


def coverage(recs: dict[int, list[int]], users, catalog_size: int, n: int) -> float:
    seen = {i for u in users for i in recs.get(u, [])[:n]}
    return float(len(seen) / catalog_size) if catalog_size else 0.0


def evaluate_recommendations(
    name: str,
    recs: dict[int, list[int]],
    targets: dict[int, set[int]],
    users,
    catalog_size: int,
    n: int,
) -> dict:
    return {
        "model": name,
        f"precision@{n}": round(precision_at_n(recs, targets, users, n), 5),
        f"recall@{n}": round(recall_at_n(recs, targets, users, n), 5),
        f"map@{n}": round(map_at_n(recs, targets, users, n), 5),
        f"hit_rate@{n}": round(hit_rate_at_n(recs, targets, users, n), 5),
        "coverage": round(coverage(recs, users, catalog_size, n), 5),
        "n_users": len(users),
    }

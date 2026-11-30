"""Дополнительные метрики: пустые C(u), cold-start, разреженность."""
from __future__ import annotations

import numpy as np

from .metrics import evaluate_recommendations


def empty_candidates_share(candidates: dict[int, list[int]], users) -> float:
    if not users:
        return 0.0
    return float(np.mean([1.0 if not candidates.get(u) else 0.0 for u in users]))


def candidate_size_stats(candidates: dict[int, list[int]], users) -> dict:
    sizes = np.array([len(candidates.get(u, [])) for u in users], dtype=np.float64)
    if sizes.size == 0:
        return {"cand_mean": 0.0, "cand_p50": 0.0, "cand_p90": 0.0}
    return {
        "cand_mean": round(float(sizes.mean()), 2),
        "cand_p50": round(float(np.percentile(sizes, 50)), 2),
        "cand_p90": round(float(np.percentile(sizes, 90)), 2),
    }


def cold_start_report(
    name: str,
    recs: dict[int, list[int]],
    targets: dict[int, set[int]],
    cold_users: list[int],
    catalog_size: int,
    n: int,
) -> dict:
    if not cold_users:
        return {"model": f"{name} [cold-start]", "n_users": 0}
    row = evaluate_recommendations(f"{name} [cold-start]", recs, targets, cold_users, catalog_size, n)
    row["n_users"] = len(cold_users)
    return row


def sparsity_stats(split) -> dict:
    sizes = np.array([len(split.history_items[u]) for u in split.users], dtype=np.float64)
    target_sizes = np.array([len(split.val_items[u]) for u in split.users], dtype=np.float64)
    return {
        "history_items_mean": round(float(sizes.mean()), 2),
        "history_items_p50": round(float(np.percentile(sizes, 50)), 2),
        "target_items_mean": round(float(target_sizes.mean()), 2),
    }

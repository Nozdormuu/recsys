"""Baseline и ablation-ветки, которые сравниваются с A1/A2/A3.

Правило спецификации: baseline/ablation считаются на том же split,
с теми же N и seed, что и основные архитектуры.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .arch.base import ArchResult
from .config import Config
from .models.rules import candidates_from_rules
from .arch.common import popularity_from_history, timer, top_by_popularity

log = logging.getLogger(__name__)


def baseline_popularity(cfg: Config, split, products: pd.DataFrame) -> ArchResult:
    pop = popularity_from_history(split, products)
    ranked = [i for i, _ in sorted(pop.items(), key=lambda kv: -kv[1])]
    n = cfg.n_recommendations
    top_n, cands = {}, {}
    with timer() as t:
        for u in split.users:
            hist = split.history_items[u]
            pool = [i for i in ranked if i not in hist][: cfg.max_candidates]
            cands[u] = pool
            top_n[u] = pool[:n]
    return ArchResult("baseline_popularity", top_n, cands, latency_ms=t["ms"])


def baseline_random(cfg: Config, split, products: pd.DataFrame) -> ArchResult:
    rng = np.random.default_rng(cfg.seed)
    items = products["product_id"].to_numpy()
    n = cfg.n_recommendations
    top_n, cands = {}, {}
    with timer() as t:
        for u in split.users:
            hist = split.history_items[u]
            pool = [int(i) for i in rng.choice(items, size=3 * n, replace=False) if int(i) not in hist]
            cands[u] = pool
            top_n[u] = pool[:n]
    return ArchResult("baseline_random", top_n, cands, latency_ms=t["ms"])


def ablation_fp_only(
    cfg: Config, split, global_rules, explainer_users: list[int] | None = None
) -> ArchResult:
    """A1 без K-means и A2 без NB: глобальные правила, ранжирование по lift."""
    n = cfg.n_recommendations
    top_n, cands = {}, {}
    with timer() as t:
        for u in split.users:
            hist = split.history_items[u]
            pool = candidates_from_rules(
                global_rules,
                hist,
                exclude=hist,
                rank_metric="lift",
                max_candidates=cfg.max_candidates,
                mode=cfg.antecedent_match,
            )
            cands[u] = pool
            top_n[u] = pool[:n]
    return ArchResult("ablation_fp_lift_only", top_n, cands, latency_ms=t["ms"])


def nb_full_catalog(
    cfg: Config,
    split,
    products: pd.DataFrame,
    user_bins: np.ndarray,
    item_to_idx: dict[int, int],
    global_nb,
    pool_size: int = 3000,
) -> ArchResult:
    """A3 без FP-Growth: NB ранжирует популярностный пул вместо C(u).

    Каталог сортируется по популярности **один раз**, а не заново на
    каждого пользователя: пул для пользователя — первые ``pool_size``
    товаров глобального рейтинга, которых нет в его истории. Это в точности
    эквивалентно ``top_by_popularity(pop, pool_size, exclude=hist)``
    (порядок и tie-break те же), но без O(users × catalog·log catalog).
    """
    pop = popularity_from_history(split, products)
    ranked = [i for i, _ in sorted(pop.items(), key=lambda kv: -kv[1])]
    n = cfg.n_recommendations
    top_n, cands = {}, {}
    with timer() as t:
        for ui, u in enumerate(split.users):
            hist = split.history_items[u]
            pool: list[int] = []
            for item in ranked:
                if item in hist:
                    continue
                pool.append(item)
                if len(pool) >= pool_size:
                    break
            cands[u] = pool[: cfg.max_candidates]
            idx = np.array([item_to_idx[i] for i in pool if i in item_to_idx], dtype=np.int32)
            kept = [i for i in pool if i in item_to_idx]
            scores = global_nb.score(idx, user_bins[ui])
            order = np.argsort(-scores)
            top_n[u] = [kept[j] for j in order[:n]]
    return ArchResult("ablation_nb_no_rules", top_n, cands, latency_ms=t["ms"])

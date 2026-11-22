"""A1 — контрольная/fallback: правила + кластер + ID3.

FP-Growth строит глобальные правила; для каждого кластера они
фильтруются по поддержке внутри кластера, финально ранжирует
lift/confidence правил, ID3 только объясняет. NB здесь не участвует.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ..config import Config
from ..models import explain as ex
from ..models.cluster import ClusterModel
from ..models.nb import Binner
from ..models.rules import (
    RuleSet,
    candidates_from_rules,
    filter_rules_per_cluster,
    rule_metrics_for_candidates,
)
from .base import ArchResult
from .common import (
    ItemInfo,
    build_pair_dataset,
    popularity_from_history,
    timer,
    top_by_popularity,
)

log = logging.getLogger(__name__)


def run_a1(
    cfg: Config,
    split,
    products: pd.DataFrame,
    user_bins: np.ndarray,
    binner: Binner,
    clusters: np.ndarray,
    item_info: ItemInfo,
    global_rules: RuleSet,
    explainer_users: list[int],
) -> ArchResult:
    users = split.users
    n = cfg.n_recommendations
    rank_metric = "lift"

    with timer() as t_mine:
        mask = np.array([bool(split.history_items[u]) for u in users], dtype=bool)
        per_cluster = filter_rules_per_cluster(
            cfg,
            global_rules,
            split.transactions(cfg.transaction_level),
            np.asarray(clusters)[mask],
        )

    top_n: dict[int, list[int]] = {}
    candidates: dict[int, list[int]] = {}
    fallback = 0
    rule_metrics: dict[int, pd.DataFrame] = {}
    explainer_user_set = set(explainer_users)
    pop = popularity_from_history(split, products)

    with timer() as t_infer:
        for ui, u in enumerate(users):
            history = split.history_items[u]
            rs = per_cluster.get(int(clusters[ui]))
            if rs is None or rs.rules.empty:
                rs = global_rules
            pool = candidates_from_rules(
                rs,
                history,
                exclude=history,
                rank_metric=rank_metric,
                max_candidates=cfg.max_candidates,
                mode=cfg.antecedent_match,
            )
            if not pool:
                pool = top_by_popularity(pop, cfg.max_candidates, exclude=history)
                fallback += 1
            candidates[u] = pool
            top_n[u] = pool[:n]
            if u in explainer_user_set:
                rule_metrics[u] = rule_metrics_for_candidates(rs, history, pool, mode=cfg.antecedent_match)

    with timer() as t_explain:
        pair = build_pair_dataset(
            cfg,
            split,
            explainer_users,
            candidates,
            top_n,
            user_bins,
            binner,
            item_info,
            rule_metrics,
            max_rows=cfg.explainer_train_rows,
            seed=cfg.seed,
        )
        boot = ex.bootstrap_rows(pair.X, pair.y, cfg.stability_bootstrap, seed=cfg.seed) if len(pair) else []
        id3 = ex.ID3Tree(cfg.explainer_max_depth, cfg.explainer_min_samples_leaf, pair.feature_names)
        id3.fit(pair.X, pair.y)
        reports = [
            ex.evaluate_explainer(id3, pair.X, pair.y, "ID3", "top-N правил (A1)", X_boot=boot)
        ]
        oner = ex.OneR(pair.feature_names).fit(pair.X, pair.y)
        reports.append(
            ex.evaluate_explainer(oner, pair.X, pair.y, "1R (ablation)", "top-N правил (A1)", X_boot=boot)
        )

    n_clusters = len({int(c) for c in clusters})
    log.info("A1 done: clusters=%d, fallback=%d, rules=%d", n_clusters, fallback, len(global_rules.rules))

    return ArchResult(
        name="A1",
        top_n=top_n,
        candidates=candidates,
        explainers=reports,
        latency_ms=t_mine["ms"] + t_infer["ms"] + t_explain["ms"],
        fallback_users=fallback,
        extras={
            "clusters": float(n_clusters),
            "global_rules": float(len(global_rules.rules)),
            "rule_rules_mean": float(np.mean([len(r.rules) for r in per_cluster.values()])) if per_cluster else 0.0,
            "mine_ms": round(t_mine["ms"], 1),
            "infer_ms": round(t_infer["ms"], 1),
            "explain_ms": round(t_explain["ms"], 1),
            "per_user_ms": round(t_infer["ms"] / max(len(users), 1), 4),
            "explain_rows": float(len(pair)),
        },
        notes=[
            "FINAL RANKER: lift/confidence правил кластера (NB не участвует)",
            "Кандидаты: глобальные правила, отфильтрованные по поддержке в кластере",
            "Объяснитель: ID3 по (user + item/rule) признакам, target = попадание в top-N",
        ],
    )

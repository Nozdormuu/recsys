"""A3 — целевая: FP-Growth кандидаты, K-means контекст, NB ранжирует, ID3 объясняет.

Разделение ролей жёсткое:
    FP-Growth -> только C(u), финального решения не принимает;
    K-means   -> только контекст для NB;
    NB        -> единственный финальный ранжировщик;
    ID3       -> только объяснение ранжирования.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ..config import Config
from ..models import explain as ex
from ..models.nb import Binner, ItemNB, user_item_pairs
from ..models.rules import RuleSet, candidates_from_rules, rule_metrics_for_candidates
from .base import ArchResult
from .common import ItemInfo, build_pair_dataset, popularity_from_history, timer, top_by_popularity

log = logging.getLogger(__name__)


def _fit_nb_models(
    cfg: Config,
    split,
    user_bins: np.ndarray,
    clusters: np.ndarray,
    nb_items: list[int],
    item_to_idx: dict[int, int],
    mode: str,
) -> tuple[ItemNB, dict[int, ItemNB], np.ndarray]:
    ui, ii, w = user_item_pairs(split, item_to_idx)
    n_items = len(nb_items)
    bin_sizes = [int(user_bins[:, j].max()) + 1 for j in range(user_bins.shape[1])]

    if mode == "cluster_feature":
        bins_aug = np.column_stack([user_bins, clusters.astype(np.int16)]).astype(np.int16)
        bin_sizes = bin_sizes + [int(clusters.max()) + 1]
        global_nb = ItemNB(bin_sizes, alpha=cfg.nb_smoothing).fit(bins_aug[ui], ii, n_items, w)
        return global_nb, {}, bins_aug

    global_nb = ItemNB(bin_sizes, alpha=cfg.nb_smoothing).fit(user_bins[ui], ii, n_items, w)
    if mode == "global":
        return global_nb, {}, user_bins
    per_cluster: dict[int, ItemNB] = {}
    for c in sorted({int(v) for v in clusters}):
        users_c = np.flatnonzero(clusters == c)
        if len(users_c) < cfg.cluster_min_users:
            continue
        mask = np.isin(ui, users_c)
        if mask.sum() == 0:
            continue
        local = ItemNB(bin_sizes, alpha=cfg.nb_smoothing).fit(user_bins[ui[mask]], ii[mask], n_items, w[mask])
        per_cluster[c] = global_nb.blend(local, strength=float(cfg.cluster_min_users))
    return global_nb, per_cluster, user_bins


def build_a3_candidates(
    cfg: Config,
    split,
    global_rules: RuleSet,
    explainer_users: list[int],
    precomputed_cands: dict[int, list[int]] | None = None,
) -> tuple[dict[int, list[int]], dict[int, pd.DataFrame]]:
    """Кандидаты C(u) и метрики правил для A3 — не зависят от nb_mode.

    Считаются один раз и переиспользуются во всех вариантах A3
    (per_cluster / global / cluster_feature), чтобы не перебирать правила
    для каждого пользователя по несколько раз. Если кандидаты уже посчитаны
    (например, для подбора k), их можно передать через ``precomputed_cands``.
    """
    if precomputed_cands is not None:
        cands = precomputed_cands
    else:
        cands = {}
        for u in split.users:
            history = split.history_items[u]
            cands[u] = candidates_from_rules(
                global_rules,
                history,
                exclude=history,
                rank_metric="lift",
                max_candidates=cfg.max_candidates,
                mode=cfg.antecedent_match,
            )
    rule_metrics: dict[int, pd.DataFrame] = {}
    explainer_user_set = set(explainer_users)
    for u in explainer_user_set:
        if u not in cands:
            continue
        history = split.history_items[u]
        rule_metrics[u] = rule_metrics_for_candidates(
            global_rules, history, cands[u], mode=cfg.antecedent_match
        )
    return cands, rule_metrics


def run_a3(
    cfg: Config,
    split,
    products: pd.DataFrame,
    feats: pd.DataFrame,
    user_bins: np.ndarray,
    binner: Binner,
    clusters: np.ndarray,
    item_info: ItemInfo,
    global_rules: RuleSet,
    explainer_users: list[int],
    nb_mode: str = "per_cluster",
    precomputed: tuple[dict[int, list[int]], dict[int, pd.DataFrame]] | None = None,
) -> ArchResult:
    users = split.users
    n = cfg.n_recommendations
    pop = popularity_from_history(split, products)

    with timer() as t_cand:
        if precomputed is not None:
            cands, rule_metrics = precomputed
        else:
            cands, rule_metrics = build_a3_candidates(cfg, split, global_rules, explainer_users)
        empty_before_fallback = sum(1 for v in cands.values() if not v)

    nb_items = sorted(products["product_id"].astype(int).tolist())
    item_to_idx = {pid: i for i, pid in enumerate(nb_items)}
    with timer() as t_nb:
        global_nb, per_cluster, bins_used = _fit_nb_models(
            cfg, split, user_bins, clusters, nb_items, item_to_idx, nb_mode
        )

    top_n: dict[int, list[int]] = {}
    candidates: dict[int, list[int]] = {}
    fallback = 0
    with timer() as t_rank:
        for ui, u in enumerate(users):
            pool = cands[u]
            candidates[u] = pool
            if not pool:
                top_n[u] = top_by_popularity(pop, n, exclude=split.history_items[u])
                fallback += 1
                continue
            idx = np.array([item_to_idx[int(i)] for i in pool if int(i) in item_to_idx], dtype=np.int32)
            kept = [int(i) for i in pool if int(i) in item_to_idx]
            if idx.size == 0:
                top_n[u] = top_by_popularity(pop, n, exclude=split.history_items[u])
                fallback += 1
                continue
            model = per_cluster.get(int(clusters[ui]), global_nb) if nb_mode == "per_cluster" else global_nb
            scores = model.score(idx, bins_used[ui])
            order = np.argsort(-scores)
            top_n[u] = [kept[j] for j in order[:n]]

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
        reports = []
        if len(pair):
            id3 = ex.ID3Tree(cfg.explainer_max_depth, cfg.explainer_min_samples_leaf, pair.feature_names)
            id3.fit(pair.X, pair.y)
            reports.append(
                ex.evaluate_explainer(id3, pair.X, pair.y, "ID3", "NB-ранжирование (A3)", X_boot=boot)
            )
            oner = ex.OneR(pair.feature_names).fit(pair.X, pair.y)
            reports.append(
                ex.evaluate_explainer(oner, pair.X, pair.y, "1R (ablation)", "NB-ранжирование (A3)", X_boot=boot)
            )

    log.info(
        "A3 done (%s): clusters=%d, fallback=%d, empty C(u)=%d, per-cluster NB=%d",
        nb_mode,
        len({int(c) for c in clusters}),
        fallback,
        empty_before_fallback,
        len(per_cluster),
    )

    return ArchResult(
        name="A3",
        top_n=top_n,
        candidates=candidates,
        explainers=reports,
        latency_ms=t_cand["ms"] + t_nb["ms"] + t_rank["ms"] + t_explain["ms"],
        fallback_users=fallback,
        extras={
            "clusters": float(len({int(c) for c in clusters})),
            "nb_mode": nb_mode,
            "per_cluster_nb": float(len(per_cluster)),
            "empty_cu": float(empty_before_fallback),
            "cand_ms": round(t_cand["ms"], 1),
            "nb_ms": round(t_nb["ms"], 1),
            "rank_ms": round(t_rank["ms"], 1),
            "explain_ms": round(t_explain["ms"], 1),
            "per_user_ms": round(t_rank["ms"] / max(len(users), 1), 4),
        },
        notes=[
            "FINAL RANKER: Naive Bayes (единственный)",
            "Объяснитель: ID3 по (user + item/rule) признакам, target = попадание в top-N NB",
        ],
    )

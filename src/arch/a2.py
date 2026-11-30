"""A2 — experimental/reference: кластер -> NB-категория -> FP-Growth -> 1R.

Категория NB стоит на критическом пути: правила жёстко фильтруются
top-K категориями пользователя, финально ранжирует lift правил.
1R не генерирует рекомендации, он объясняет выбор категории.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ..config import Config
from ..models import explain as ex
from ..models.nb import Binner, CategoryNB, user_category_pairs
from ..models.rules import RuleSet, rule_metrics_for_candidates
from .base import ArchResult
from .common import ItemInfo, build_pair_dataset, popularity_from_history, timer, top_by_popularity

log = logging.getLogger(__name__)


def run_a2(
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
) -> ArchResult:
    users = split.users
    n = cfg.n_recommendations
    pop = popularity_from_history(split, products)

    cat_ids = sorted(products["department_id"].dropna().unique().tolist())
    cat_to_idx = {int(c): i for i, c in enumerate(cat_ids)}
    n_categories = len(cat_ids)

    with timer() as t_nb:
        bins = np.column_stack([user_bins, clusters.astype(np.int16)]).astype(np.int16)
        bin_sizes = [binner.bin_count(j) for j in range(user_bins.shape[1])] + [int(clusters.max()) + 1]
        ui, ci, w = user_category_pairs(split, products, "department_id")
        y = np.array([cat_to_idx[int(c)] for c in ci], dtype=np.int32)
        nb = CategoryNB(n_categories, bin_sizes, alpha=cfg.nb_smoothing).fit(bins[ui], y, w)
        top_cats: dict[int, set[int]] = {}
        nb_top1: dict[int, int] = {}
        for ui_idx, u in enumerate(users):
            ids = nb.top_k(bins[ui_idx], cfg.top_k_categories)
            top_cats[u] = {int(cat_ids[i]) for i in ids}
            nb_top1[u] = int(cat_ids[ids[0]])
        latency_nb = t_nb["ms"]

    item2dept = products.set_index("product_id")["department_id"].to_dict()

    # Быстрый доступ к правилам без копий DataFrame: консеквенты, lift и
    # битовая маска отделов консеквентов на каждое правило. Фильтр A2 по
    # top-K отделам сводится к одному numpy-сравнению масок вместо
    # построчного ``cons.map(lambda ...)`` по всем подходящим правилам.
    cons_arr = global_rules.rules["cons"].to_numpy()
    lift_arr = global_rules.rules["lift"].to_numpy(dtype=np.float64)
    dept_values = sorted({int(v) for v in products["department_id"].dropna().unique()})
    dept_bit = {d: i for i, d in enumerate(dept_values)}
    rule_dept_mask = np.zeros(len(global_rules.rules), dtype=np.int64)
    for rid, cons in enumerate(cons_arr):
        mask_bits = 0
        for item in cons:
            bit = dept_bit.get(item2dept.get(int(item)))
            if bit is not None:
                mask_bits |= 1 << bit
        rule_dept_mask[rid] = mask_bits

    top_n: dict[int, list[int]] = {}
    candidates: dict[int, list[int]] = {}
    rule_metrics: dict[int, pd.DataFrame] = {}
    explainer_user_set = set(explainer_users)
    fallback = 0

    with timer() as t_infer:
        for u in users:
            history = split.history_items[u]
            depts = top_cats[u]
            user_mask = 0
            for dept in depts:
                bit = dept_bit.get(int(dept))
                if bit is not None:
                    user_mask |= 1 << bit
            ids = global_rules.match(history, mode=cfg.antecedent_match)
            pool: list[int] = []
            filtered_ids: np.ndarray = ids[:0]
            if ids.size:
                order = np.argsort(-lift_arr[ids], kind="stable")
                ids_sorted = ids[order]
                keep = (rule_dept_mask[ids_sorted] & user_mask) != 0
                filtered_ids = ids_sorted[keep]
                seen: dict[int, None] = {}
                for cons in cons_arr[filtered_ids]:
                    for item in cons:
                        item = int(item)
                        dept = item2dept.get(item)
                        if item in history or item in seen or dept not in depts:
                            continue
                        seen[item] = None
                        if len(seen) >= cfg.max_candidates:
                            break
                    if len(seen) >= cfg.max_candidates:
                        break
                pool = list(seen)
            if not pool:
                pool = top_by_popularity(pop, cfg.max_candidates, exclude=history)
                fallback += 1
            candidates[u] = pool
            top_n[u] = pool[:n]
            if u in explainer_user_set:
                rm = rule_metrics_for_candidates(global_rules, history, pool, mode=cfg.antecedent_match)
                if not rm.empty and filtered_ids.size:
                    allowed: set[int] = set()
                    for cons in cons_arr[filtered_ids]:
                        for item in cons:
                            allowed.add(int(item))
                    rm = rm[rm["product_id"].isin(allowed)]
                rule_metrics[u] = rm

    with timer() as t_explain:
        target = np.array([nb_top1[u] for u in users], dtype=np.int32)
        cat_index = {int(c): i for i, c in enumerate(cat_ids)}
        y_cat = np.array([cat_index[v] for v in target], dtype=np.int32)
        X_expl = bins
        oner = ex.OneR(list(feats.columns) + ["cluster"]).fit(X_expl, y_cat)
        boot = ex.bootstrap_rows(X_expl, y_cat, cfg.stability_bootstrap, seed=cfg.seed)
        reports = [
            ex.evaluate_explainer(oner, X_expl, y_cat, "1R", "NB-категория (A2)", X_boot=boot),
        ]
        id3_cat = ex.ID3Tree(cfg.explainer_max_depth, cfg.explainer_min_samples_leaf, list(feats.columns) + ["cluster"])
        id3_cat.fit(X_expl, y_cat)
        reports.append(
            ex.evaluate_explainer(id3_cat, X_expl, y_cat, "ID3 (ablation)", "NB-категория (A2)", X_boot=boot)
        )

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
            max_rows=min(cfg.explainer_train_rows, 60000),
            seed=cfg.seed,
        )
        if len(pair):
            id3_pair = ex.ID3Tree(cfg.explainer_max_depth, cfg.explainer_min_samples_leaf, pair.feature_names)
            id3_pair.fit(pair.X, pair.y)
            reports.append(
                ex.evaluate_explainer(
                    id3_pair,
                    pair.X,
                    pair.y,
                    "ID3 (pair ablation)",
                    "top-N правил после категорийного фильтра (A2)",
                )
            )

    avg_pool = float(np.mean([len(v) for v in candidates.values()])) if candidates else 0.0
    log.info("A2 done: categories=%d, fallback=%d, mean pool=%.1f", n_categories, fallback, avg_pool)

    return ArchResult(
        name="A2",
        top_n=top_n,
        candidates=candidates,
        explainers=reports,
        latency_ms=latency_nb + t_infer["ms"] + t_explain["ms"],
        fallback_users=fallback,
        extras={
            "clusters": float(len({int(c) for c in clusters})),
            "categories": float(n_categories),
            "top_k_categories": float(cfg.top_k_categories),
            "cand_mean": round(avg_pool, 2),
            "nb_ms": round(latency_nb, 1),
            "infer_ms": round(t_infer["ms"], 1),
            "explain_ms": round(t_explain["ms"], 1),
            "per_user_ms": round(t_infer["ms"] / max(len(users), 1), 4),
        },
        notes=[
            "FINAL RANKER: lift правил после жёсткого top-K категорийного фильтра",
            "Объяснитель: 1R по пользовательским признакам, target = категория, выбранная NB",
        ],
    )

"""Сборка «демо-бандла»: всё, что нужно UI в одном объекте.

Бандл один раз собирается из артефактов эксперимента (``--tag``) и кэшируется
в ``artifacts/ui_bundle_<tag>.joblib``. В него входят:

    * продуктовый каталог и популярность;
    * правила FP-Growth (глобальные) и маска «правило поддерживается в кластере»
      для A1;
    * K-means, бинаризатор пользовательских признаков, шаблон признаков;
    * Naive Bayes: item-NB (глобальный и per-cluster) и category-NB;
    * профили реальных пользователей (история, следующий заказ, кластер);
    * классические модели (popularity, item-CF, user-CF, SVD).

Бандл не содержит ничего, что требует val/test для рекомендаций: val/test
используются только для честной проверки «попали ли в следующий заказ».
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from ..arch.a3 import _fit_nb_models
from ..arch.common import build_item_info, popularity_from_history
from ..classic import CLASSIC_MODELS, make_model
from ..config import ARTIFACTS_DIR, Config, default_config
from ..data.features import build_user_features
from ..data.loader import load_all
from ..data.split import build_split
from ..models.cluster import ClusterModel, fit_clusters
from ..models.nb import Binner, CategoryNB, ItemNB, user_category_pairs
from ..models.rules import RuleSet, _rule_counts_in_transactions

log = logging.getLogger(__name__)


@dataclass
class UserProfile:
    user_id: int
    history: list[int]
    next_order: list[int]
    val_items: list[int]
    cluster: int
    baskets: int


@dataclass
class DemoBundle:
    tag: str
    cfg: Config
    products: pd.DataFrame
    popularity: dict[int, float]
    top_popular: list[int]
    rules: RuleSet
    cluster_rule_mask: np.ndarray
    cluster_model: ClusterModel
    binner: Binner
    feature_columns: list[str]
    feats_template: pd.DataFrame
    nb_global: ItemNB
    nb_per_cluster: dict[int, ItemNB]
    nb_items: list[int]
    item_to_idx: dict[int, int]
    bin_sizes: list[int]
    category_nb: CategoryNB
    category_ids: list[int]
    user_bins: np.ndarray
    users: list[int]
    profiles: dict[int, UserProfile]
    classic: dict[str, Any]
    stats: dict[str, Any] = field(default_factory=dict)
    built_at: float = field(default_factory=time.time)

    # ---------- ленивые справочники ----------

    @property
    def meta(self) -> dict[int, dict[str, Any]]:
        cached = self.__dict__.get("_meta_cache")
        if cached is None:
            cached = {
                int(r.product_id): {
                    "name": str(r.product_name),
                    "aisle": str(r.aisle),
                    "department": str(r.department),
                    "department_id": int(r.department_id),
                }
                for r in self.products.itertuples(index=False)
            }
            self.__dict__["_meta_cache"] = cached
        return cached

    @property
    def department_names(self) -> dict[int, str]:
        cached = self.__dict__.get("_dept_cache")
        if cached is None:
            cached = {
                int(r.department_id): str(r.department)
                for r in self.products.drop_duplicates("department_id")[
                    ["department_id", "department"]
                ].itertuples(index=False)
            }
            self.__dict__["_dept_cache"] = cached
        return cached

    @property
    def catalog(self) -> list[int]:
        return [int(v) for v in self.products["product_id"].to_numpy()]

    @property
    def user_row(self) -> dict[int, int]:
        cached = self.__dict__.get("_user_row_cache")
        if cached is None:
            cached = {int(u): i for i, u in enumerate(self.users)}
            self.__dict__["_user_row_cache"] = cached
        return cached

    # ---------- персистентность ----------

    @staticmethod
    def path_for(tag: str) -> Path:
        return Path(ARTIFACTS_DIR) / f"ui_bundle_{tag}.joblib"

    def save(self, path: Path | None = None) -> Path:
        target = Path(path) if path is not None else self.path_for(self.tag)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {k: v for k, v in self.__dict__.items() if not k.startswith("_")}
        joblib.dump(payload, target, compress=3)
        return target

    @classmethod
    def load(cls, path: Path) -> "DemoBundle":
        payload = joblib.load(path)
        return cls(**payload)


def config_from_meta(tag: str) -> Config | None:
    """Восстанавливает конфигурацию прогона из ``run_meta_<tag>.json``.

    Это гарантирует, что демо использует те же split/seed/пороги, что и
    эксперимент, артефакты которого мы загружаем.
    """
    path = Path(ARTIFACTS_DIR) / f"run_meta_{tag}.json"
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8")).get("config", {})
    except (OSError, json.JSONDecodeError):
        return None
    for key in ("cache_dir", "tables_dir"):
        raw.pop(key, None)
    try:
        return Config(**raw)
    except TypeError:
        return None


def _load_artifacts(tag: str) -> tuple[RuleSet, ClusterModel]:
    rules_path = Path(ARTIFACTS_DIR) / f"rules_{tag}.parquet"
    kmeans_path = Path(ARTIFACTS_DIR) / f"kmeans_{tag}.joblib"
    if not rules_path.exists() or not kmeans_path.exists():
        raise FileNotFoundError(
            f"Нет артефактов для tag='{tag}'. Сначала выполните:\n"
            f"  .venv\\Scripts\\python.exe run_experiments.py --smoke\n"
            f"(ожидаются {rules_path.name} и {kmeans_path.name} в {ARTIFACTS_DIR})"
        )
    return RuleSet.load(rules_path), ClusterModel.load(kmeans_path)


def _nb_universe(rules: RuleSet, popularity: dict[int, float], max_popular: int = 1500) -> list[int]:
    """Объекты для item-NB: всё, что встречается в консеквентах правил, + топ популярности.

    Ограничение универсума не меняет ранжирование внутри C(u): аддитивная
    константа нормировки prior'а одинакова для всех кандидатов.
    """
    items: set[int] = set()
    if not rules.rules.empty:
        for cons in rules.rules["cons"].to_numpy():
            items.update(int(v) for v in cons)
    top = [pid for pid, _ in sorted(popularity.items(), key=lambda kv: -kv[1])[:max_popular]]
    items.update(int(v) for v in top)
    return sorted(items)


def _cluster_rule_mask(
    cfg: Config,
    rules: RuleSet,
    split,
    clusters: np.ndarray,
) -> np.ndarray:
    """Маска (n_clusters × n_rules): правило поддерживается внутри кластера."""
    n_rules = len(rules.rules)
    n_clusters = int(clusters.max()) + 1 if len(clusters) else 1
    mask = np.zeros((max(n_clusters, 1), n_rules), dtype=bool)
    if rules.rules.empty:
        return mask
    tx = split.transactions(cfg.transaction_level)
    for c in range(n_clusters):
        sub = [set(t) for t, cl in zip(tx, clusters) if int(cl) == c]
        n = len(sub)
        if n == 0:
            continue
        min_count = max(2, int(np.ceil(cfg.min_support * n)))
        counts = _rule_counts_in_transactions(rules, sub)
        mask[c] = counts >= min_count
        log.info(
            "A1 mask: cluster %d keeps %d/%d rules (transactions=%d)",
            c,
            int(mask[c].sum()),
            n_rules,
            n,
        )
    return mask


def _fit_category_nb(cfg: Config, split, products, user_bins, clusters, binner):
    cat_ids = sorted(products["department_id"].dropna().unique().tolist())
    cat_to_idx = {int(c): i for i, c in enumerate(cat_ids)}
    bins = np.column_stack([user_bins, clusters.astype(np.int16)]).astype(np.int16)
    bin_sizes = [binner.bin_count(j) for j in range(user_bins.shape[1])] + [int(clusters.max()) + 1]
    ui, ci, w = user_category_pairs(split, products, "department_id")
    y = np.array([cat_to_idx[int(c)] for c in ci], dtype=np.int32)
    nb = CategoryNB(len(cat_ids), bin_sizes, alpha=cfg.nb_smoothing).fit(bins[ui], y, w)
    return nb, cat_ids, bins


def build_bundle(tag: str = "smoke", cfg: Config | None = None) -> DemoBundle:
    cfg = cfg or config_from_meta(tag) or default_config()
    started = time.time()

    log.info("[bundle] loading data and split")
    data = load_all(cfg)
    split = build_split(cfg, data)
    products = data["products"]

    log.info("[bundle] loading artifacts: rules + kmeans")
    rules, cluster_model = _load_artifacts(tag)

    log.info("[bundle] user features + binning")
    feats = _user_feats(cfg, split, products)
    clusters = cluster_model.predict(feats)
    n_clusters = int(clusters.max()) + 1
    binner = Binner.fit(feats, list(feats.columns), cfg.n_bins)
    user_bins = binner.transform(feats)
    feats_template = feats.median(numeric_only=True).to_frame().T
    feats_template = feats_template.reindex(columns=list(feats.columns)).fillna(0.0)

    log.info("[bundle] popularity + item info")
    popularity = popularity_from_history(split, products)
    top_popular = [pid for pid, _ in sorted(popularity.items(), key=lambda kv: -kv[1])]
    build_item_info(cfg, products, popularity, split)

    log.info("[bundle] cluster rule mask for A1")
    cluster_rule_mask = _cluster_rule_mask(cfg, rules, split, clusters)

    log.info("[bundle] fitting Naive Bayes (item + category)")
    nb_items = _nb_universe(rules, popularity)
    item_to_idx = {pid: i for i, pid in enumerate(nb_items)}
    nb_global, nb_per_cluster, _ = _fit_nb_models(
        cfg, split, user_bins, clusters, nb_items, item_to_idx, "per_cluster"
    )
    category_nb, category_ids, _ = _fit_category_nb(
        cfg, split, products, user_bins, clusters, binner
    )
    bin_sizes = [int(user_bins[:, j].max()) + 1 for j in range(user_bins.shape[1])]

    log.info("[bundle] fitting classic recommenders")
    classic: dict[str, Any] = {}
    for name in CLASSIC_MODELS:
        t0 = time.perf_counter()
        classic[name] = make_model(name, cfg).fit(split, products)
        log.info("[bundle] classic %-12s fit in %.1fs", name, time.perf_counter() - t0)

    log.info("[bundle] user profiles")
    profiles: dict[int, UserProfile] = {}
    user_index = {int(u): i for i, u in enumerate(split.users)}
    for u in split.users:
        u = int(u)
        idx = user_index[u]
        profiles[u] = UserProfile(
            user_id=u,
            history=sorted(int(i) for i in split.history_items[u]),
            next_order=sorted(int(i) for i in split.test_items.get(u, set())),
            val_items=sorted(int(i) for i in split.val_items.get(u, set())),
            cluster=int(clusters[idx]),
            baskets=len(split.history_orders.get(u, [])),
        )

    stats = {
        "tag": tag,
        "users": len(split.users),
        "cold_users": len(split.cold_users),
        "catalog": int(products["product_id"].nunique()),
        "rules": int(len(rules.rules)),
        "clusters": n_clusters,
        "silhouette": round(float(cluster_model.silhouette), 4),
        "nb_items": len(nb_items),
        "departments": len(category_ids),
        "built_sec": round(time.time() - started, 1),
        "n_recommendations": cfg.n_recommendations,
        "max_candidates": cfg.max_candidates,
        "top_k_categories": cfg.top_k_categories,
        "min_support": cfg.min_support,
        "min_confidence": cfg.min_confidence,
        "min_lift": cfg.min_lift,
        "transaction_level": cfg.transaction_level,
        "has_holdout": round(
            float(np.mean([1.0 if split.test_items.get(int(u)) else 0.0 for u in split.users])), 4
        ),
    }
    log.info("[bundle] done in %.1fs", stats["built_sec"])
    return DemoBundle(
        tag=tag,
        cfg=cfg,
        products=products,
        popularity=popularity,
        top_popular=top_popular,
        rules=rules,
        cluster_rule_mask=cluster_rule_mask,
        cluster_model=cluster_model,
        binner=binner,
        feature_columns=list(feats.columns),
        feats_template=feats_template,
        nb_global=nb_global,
        nb_per_cluster=nb_per_cluster,
        nb_items=nb_items,
        item_to_idx=item_to_idx,
        bin_sizes=bin_sizes,
        category_nb=category_nb,
        category_ids=category_ids,
        user_bins=user_bins,
        users=[int(u) for u in split.users],
        profiles=profiles,
        classic=classic,
        stats=stats,
    )


def _user_feats(cfg: Config, split, products) -> pd.DataFrame:
    return build_user_features(cfg, split, products)


def load_or_build(tag: str = "smoke", rebuild: bool = False) -> DemoBundle:
    path = DemoBundle.path_for(tag)
    if path.exists() and not rebuild:
        log.info("[bundle] loading cached bundle %s", path)
        t0 = time.perf_counter()
        bundle = DemoBundle.load(path)
        log.info("[bundle] loaded in %.1fs", time.perf_counter() - t0)
        return bundle
    bundle = build_bundle(tag)
    target = bundle.save(path)
    log.info("[bundle] cached to %s (%.1f MB)", target, target.stat().st_size / 1e6)
    return bundle

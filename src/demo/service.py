"""Сервисный слой демо: рекомендации по корзине / реальному пользователю.

Здесь собраны все «онлайн»-пути для UI. Ни один алгоритм не видит val/test
при построении рекомендаций: следующий заказ используется только для
подсветки «попал / не попал» после выдачи.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..classic.rank_fusion import rrf_fuse
from ..models.rules import candidates_from_rules
from .bundle import DemoBundle

ALGORITHMS: list[dict[str, str]] = [
    {
        "id": "fpg_pure",
        "title": "FP-Growth (чистая реализация)",
        "kind": "pure",
        "short": "Своё FP-tree и ассоциативные правила",
        "formula": "X→Y: support, confidence, lift; C(u) = cons(X→Y), X ⊆ basket",
        "about": "Алгоритм прошлого семестра в чистом виде: собственная реализация FP-tree "
        "и майнинга частых наборов, без сторонних библиотек. Рекомендации — товары из "
        "консеквентов применимых правил, отсортированные по lift.",
    },
    {
        "id": "one_r",
        "title": "1R (чистая реализация)",
        "kind": "pure",
        "short": "Одно правило по одному признаку",
        "formula": "выбрать признак с min(error); «если признак = bin → раздел»",
        "about": "Алгоритм прошлого семестра в чистом виде: 1R выбирает один пользовательский "
        "признак и строит одноуровневые правила «bin → доминирующий раздел». Рекомендации — "
        "популярные товары предсказанного раздела.",
    },
    {
        "id": "a1",
        "title": "A1 — правила + кластер",
        "kind": "spec",
        "short": "FP-Growth + K-means + lift правил",
        "formula": "C(u) = cons(X→Y), X ⊆ history, поддержка в кластере c(u)",
        "about": "Контрольная архитектура: глобальные правила, отфильтрованные по поддержке "
        "в кластере пользователя; финально ранжирует lift/confidence правил, ID3 объясняет.",
    },
    {
        "id": "a2",
        "title": "A2 — категория NB + правила",
        "kind": "spec",
        "short": "Naive Bayes по категориям фильтрует правила",
        "formula": "P(dept | признаки, cluster) → top-K → lift правил",
        "about": "Experimental/reference: NB предсказывает top-K категорий, правила жёстко "
        "фильтруются по ним, финально решает lift; 1R объясняет выбор категории.",
    },
    {
        "id": "a3",
        "title": "A3 — правила + NB-ранжирование",
        "kind": "spec",
        "short": "FP-Growth кандидаты, NB ранжирует, ID3 объясняет",
        "formula": "P(item | bins(user), cluster) внутри C(u)",
        "about": "Целевая архитектура: FP-Growth только генерирует C(u), K-means даёт контекст, "
        "Naive Bayes — единственный финальный ранжировщик, ID3 объясняет ранжирование.",
    },
    {
        "id": "hybrid",
        "title": "Гибрид FP-Growth + 1R",
        "kind": "mix",
        "short": "RRF: правила + одно правило",
        "formula": "score = Σ_m 1/(60 + rank_m(item))",
        "about": "Объединение двух алгоритмов курса через Reciprocal Rank Fusion: ассоциативные "
        "правила (FP-Growth) и категорийное правило (1R).",
    },
    {
        "id": "popularity",
        "title": "Популярность",
        "kind": "classic",
        "short": "Топ самых покупаемых товаров (baseline)",
        "formula": "score(i) = users_with_i / N_users",
        "about": "Не персонализирован. Базовая линия, с которой сравнивают все остальные модели.",
    },
    {
        "id": "item_cf",
        "title": "Item-based CF",
        "kind": "classic",
        "short": "Доп. baseline: похожие товары",
        "formula": "score(j) = Σ_{i∈basket} cos(i, j), cos = (i·j)/(‖i‖‖j‖)",
        "about": "Дополнительный baseline (не из задания): коллаборативная фильтрация по товарам. "
        "Оставлен для сравнения с алгоритмами курса.",
    },
    {
        "id": "user_cf",
        "title": "User-based CF",
        "kind": "classic",
        "short": "Доп. baseline: похожие пользователи",
        "formula": "score(j) = Σ_{v∈Neighbors} sim(v, basket)·[j∈v]",
        "about": "Дополнительный baseline (не из задания): коллаборативная фильтрация по "
        "пользователям.",
    },
    {
        "id": "svd",
        "title": "SVD (латентные факторы)",
        "kind": "classic",
        "short": "Доп. baseline: скрытые факторы",
        "formula": "X ≈ U·Σ·Vᵀ, score = V·(Vᵀ·basket)",
        "about": "Дополнительный baseline (не из задания): усечённое SVD матрицы покупок.",
    },
]

ALGORITHM_INDEX = {a["id"]: a for a in ALGORITHMS}


@dataclass
class RecommendResult:
    algorithm: str
    items: list[dict[str, Any]]
    candidates: int
    latency_ms: float
    mode: str
    user_id: int | None
    basket_size: int
    ground_truth: list[int]
    hits: list[int]
    notes: list[str]

    def as_dict(self) -> dict[str, Any]:
        hits = set(self.hits)
        gt = set(self.ground_truth)
        return {
            "algorithm": self.algorithm,
            "items": self.items,
            "candidates": self.candidates,
            "latency_ms": round(self.latency_ms, 2),
            "mode": self.mode,
            "user_id": self.user_id,
            "basket_size": self.basket_size,
            "ground_truth": sorted(gt),
            "hits": sorted(hits),
            "hit_rate": round(len(hits) / len(gt), 4) if gt else None,
            "recall": round(len(hits) / len(gt), 4) if gt else None,
            "notes": self.notes,
        }


def _item_payload(bundle: DemoBundle, item: int, score: float, label: str, reason: str, tags: list[str]) -> dict:
    meta = bundle.meta.get(int(item), {})
    return {
        "id": int(item),
        "name": meta.get("name", f"product {item}"),
        "aisle": meta.get("aisle", "—"),
        "department": meta.get("department", "—"),
        "score": round(float(score), 6),
        "score_label": label,
        "reason": reason,
        "tags": tags,
    }


def _basket_features(bundle: DemoBundle, basket: list[int]) -> tuple[np.ndarray, int]:
    """Признаки «псевдо-пользователя» по введённой корзине: бины и кластер."""
    feats = bundle.feats_template.copy()
    meta = bundle.meta
    n = max(len(basket), 1)
    uniq = {int(i) for i in basket}
    dept_counts: dict[int, int] = {}
    for pid in uniq:
        m = meta.get(pid)
        if m:
            dept_counts[int(m["department_id"])] = dept_counts.get(int(m["department_id"]), 0) + 1
    updates = {
        "n_orders": 1.0,
        "n_items": float(n),
        "avg_basket_size": float(n),
        "std_basket_size": 0.0,
        "avg_unique_items": float(len(uniq)),
        "avg_atc_position": (n + 1) / 2.0,
        "weekend_share": 0.0,
        "unique_items": float(len(uniq)),
        "items_per_order": float(n),
        "category_diversity": float(len(uniq)) / n,
    }
    for col, val in updates.items():
        if col in feats.columns:
            feats.loc[feats.index[0], col] = val
    for col in bundle.feature_columns:
        if col.startswith("dept_share_"):
            dept = int(col.rsplit("_", 1)[1])
            feats.loc[feats.index[0], col] = dept_counts.get(dept, 0) / len(uniq)
    bins = bundle.binner.transform(feats)[0]
    cluster = int(bundle.cluster_model.predict(feats)[0])
    return bins, cluster


def _masked_rule_ids(bundle: DemoBundle, basket: list[int], cluster: int) -> np.ndarray:
    ids = bundle.rules.match(set(basket))
    if ids.size == 0:
        return ids
    mask = bundle.cluster_rule_mask[cluster] if cluster < len(bundle.cluster_rule_mask) else None
    if mask is None:
        return ids
    return ids[mask[ids]]


def _candidates_from_ids(
    bundle: DemoBundle, ids: np.ndarray, basket: list[int], max_candidates: int
) -> list[int]:
    if ids.size == 0:
        return []
    sub = bundle.rules.rules.iloc[ids].sort_values("lift", ascending=False)
    banned = {int(i) for i in basket}
    seen: dict[int, None] = {}
    for cons in sub["cons"].to_numpy():
        for item in cons:
            item = int(item)
            if item in banned or item in seen:
                continue
            seen[item] = None
            if len(seen) >= max_candidates:
                return list(seen)
    return list(seen)


def _best_rule(
    bundle: DemoBundle, ids: np.ndarray, basket: list[int], item: int
) -> dict[str, Any] | None:
    if ids.size == 0:
        return None
    sub = bundle.rules.rules.iloc[ids]
    mask = sub["cons"].map(lambda cons: int(item) in cons)
    hits = sub[mask]
    if hits.empty:
        return None
    row = hits.sort_values("lift", ascending=False).iloc[0]
    ant_names = [bundle.meta.get(int(a), {}).get("name", str(a)) for a in row["ant"]]
    return {
        "antecedent": [int(a) for a in row["ant"]],
        "antecedent_names": ant_names,
        "lift": round(float(row["lift"]), 3),
        "confidence": round(float(row["confidence"]), 3),
        "support": round(float(row["support"]), 4),
    }


def _pure_fpg_rule(bundle: DemoBundle, basket: list[int], item: int) -> dict[str, Any] | None:
    model = bundle.classic.get("fpg_pure")
    if model is None:
        return None
    rule = model.best_rule(basket, int(item))
    if not rule:
        return None
    names = [bundle.meta.get(int(a), {}).get("name", str(a)) for a in rule["antecedent"]]
    return {**rule, "antecedent_names": names}


FEATURE_LABELS = {
    "n_orders": "число заказов",
    "n_items": "всего товаров",
    "avg_basket_size": "средний размер корзины",
    "std_basket_size": "разброс размера корзины",
    "avg_unique_items": "уникальных товаров на заказ",
    "reorder_rate": "доля повторных покупок",
    "avg_atc_position": "средняя позиция в корзине",
    "mean_hour": "средний час заказа",
    "weekend_share": "доля заказов на выходных",
    "mean_days_since_prior": "средний интервал между заказами",
    "max_days_since_prior": "максимальный интервал между заказами",
    "unique_items": "уникальных товаров",
    "items_per_order": "товаров на заказ",
    "category_diversity": "разнообразие разделов",
}


def _feature_label(bundle: DemoBundle, feature: str) -> str:
    if feature in FEATURE_LABELS:
        return FEATURE_LABELS[feature]
    if feature.startswith("dept_share_"):
        dept = int(feature.rsplit("_", 1)[1])
        name = bundle.department_names.get(dept, str(dept))
        return f"доля раздела «{name}»"
    return feature


def _cat_probs(bundle: DemoBundle, bins_row: np.ndarray, cluster: int, k: int) -> list[tuple[int, float]]:
    row = np.concatenate([bins_row, np.array([cluster], dtype=np.int16)]).astype(np.int16)
    probs = bundle.category_nb.proba(row)
    order = np.argsort(-probs)[:k]
    return [(int(bundle.category_ids[i]), float(probs[i])) for i in order]


def _classic_reason(bundle: DemoBundle, algorithm: str, basket: list[int], item: int) -> tuple[str, list[str]]:
    if algorithm == "popularity":
        meta = bundle.meta.get(int(item), {})
        return f"Один из самых покупаемых товаров раздела «{meta.get('department', '—')}»", ["baseline"]
    if algorithm == "item_cf":
        model = bundle.classic["item_cf"]
        contrib: list[tuple[float, int]] = []
        for pid in basket:
            j = model.item_pos.get(int(pid))
            if j is None:
                continue
            nbrs = model.neighbors[j]
            sims = model.neighbor_sims[j]
            match = model._item_ids[nbrs] == int(item)
            if match.any():
                contrib.append((float(sims[match].max()), int(pid)))
        contrib.sort(reverse=True)
        names = [bundle.meta.get(p, {}).get("name", str(p)) for _, p in contrib[:2]]
        if names:
            return "Часто покупают вместе с: " + ", ".join(names), ["co-occurrence"]
        return "Похожие корзины пользователей", ["co-occurrence"]
    if algorithm == "user_cf":
        return "Покупали пользователи со схожими корзинами", ["neighbors"]
    if algorithm == "svd":
        return "Близок к вашей корзине в латентном пространстве", ["latent"]
    return "", []


def recommend(
    bundle: DemoBundle,
    algorithm: str,
    basket: list[int] | None = None,
    user_id: int | None = None,
    n: int | None = None,
) -> RecommendResult:
    if algorithm not in ALGORITHM_INDEX:
        raise ValueError(f"unknown algorithm: {algorithm}")
    n = int(n or bundle.cfg.n_recommendations)
    n = max(1, min(n, 50))
    basket = [int(i) for i in (basket or [])]
    mode = "basket"

    profile = None
    if user_id is not None:
        profile = bundle.profiles.get(int(user_id))
        if profile is None:
            raise ValueError(f"unknown user: {user_id}")
        if not basket:
            basket = list(profile.history)
        mode = "user"

    if not basket:
        raise ValueError("Корзина пуста: добавьте хотя бы один товар или выберите пользователя")

    started = time.perf_counter()
    notes: list[str] = []

    if mode == "user" and profile is not None:
        row_idx = bundle.user_row[profile.user_id]
        bins_row = bundle.user_bins[row_idx]
        cluster = profile.cluster
        notes.append(
            f"Режим реального пользователя: история {len(profile.history)} товаров, "
            f"кластер {cluster}. Следующий заказ показан для проверки."
        )
    else:
        bins_row, cluster = _basket_features(bundle, basket)
        notes.append(
            "Режим своей корзины: признаки пользователя приближены по корзине "
            f"(кластер {cluster}), рекомендации строятся по введённым товарам."
        )

    recs_pairs: list[tuple[int, float]] = []
    candidates_count = 0
    ids = np.empty(0, dtype=np.int32)

    if algorithm in {"popularity", "item_cf", "user_cf", "svd"}:
        model = bundle.classic[algorithm]
        recs_pairs = model.recommend(basket, n=n)
        candidates_count = len(bundle.catalog)
        if algorithm == "popularity":
            notes.append("Popularity не персонализирован — это базовая линия.")
    elif algorithm == "fpg_pure":
        model = bundle.classic["fpg_pure"]
        recs_pairs = model.recommend(basket, n=n)
        candidates_count = int(model.stats.get("cons_items", 0))
        notes.append(
            f"Своя реализация FP-Growth: {int(model.stats.get('frequent_itemsets', 0))} частых "
            f"наборов → {int(model.stats.get('rules', 0))} правил (Python, без mlxtend)."
        )
        if not recs_pairs:
            recs_pairs = [(i, 0.0) for i in bundle.top_popular if i not in set(basket)][:n]
            notes.append("Нет применимых правил: popularity-fallback.")
    elif algorithm == "one_r":
        model = bundle.classic["one_r"]
        recs_pairs = model.recommend(basket, n=n)
        dept, value = model._predict_department(basket)
        candidates_count = len(model.department_items.get(dept, []))
        if model.rule is not None:
            notes.append(
                f"1R выбрал признак: {_feature_label(bundle, model.rule.feature)} "
                f"(accuracy {model.rule.accuracy:.3f}); "
                + model.rule.describe(
                    value, model.department_names, _feature_label(bundle, model.rule.feature)
                )
                + "."
            )
        if not recs_pairs:
            recs_pairs = [(i, 0.0) for i in bundle.top_popular if i not in set(basket)][:n]
            notes.append("Нет товаров в разделе: popularity-fallback.")
    elif algorithm == "a1":
        ids = _masked_rule_ids(bundle, basket, cluster)
        pool = _candidates_from_ids(bundle, ids, basket, bundle.cfg.max_candidates)
        candidates_count = len(pool)
        if not pool:
            pool = [i for i in bundle.top_popular if i not in set(basket)][:n]
            notes.append("Пустой C(u): сработал popularity-fallback.")
        ranked = []
        if ids.size and candidates_count:
            sub = bundle.rules.rules.iloc[ids]
            best_lift: dict[int, float] = {}
            for cons, lift in zip(sub["cons"].to_numpy(), sub["lift"].to_numpy()):
                for item in cons:
                    item = int(item)
                    if item in best_lift:
                        best_lift[item] = max(best_lift[item], float(lift))
                    else:
                        best_lift[item] = float(lift)
            ranked = sorted(((i, best_lift.get(i, 0.0)) for i in pool), key=lambda kv: -kv[1])[:n]
        else:
            ranked = [(i, 1.0) for i in pool[:n]]
        recs_pairs = ranked
    elif algorithm == "a2":
        cat_pairs = _cat_probs(bundle, bins_row, cluster, bundle.cfg.top_k_categories)
        cats = {c for c, _ in cat_pairs}
        item2dept = bundle.products.set_index("product_id")["department_id"].to_dict()
        ids = bundle.rules.match(set(basket))
        seen: dict[int, float] = {}
        if ids.size:
            sub = bundle.rules.rules.iloc[ids].sort_values("lift", ascending=False)
            for cons, lift in zip(sub["cons"].to_numpy(), sub["lift"].to_numpy()):
                for item in cons:
                    item = int(item)
                    dept = item2dept.get(item)
                    if item in basket or item in seen or dept not in cats:
                        continue
                    seen[item] = float(lift)
                    if len(seen) >= bundle.cfg.max_candidates:
                        break
                if len(seen) >= bundle.cfg.max_candidates:
                    break
        candidates_count = len(seen)
        if not seen:
            seen = {i: 0.0 for i in bundle.top_popular if i not in set(basket)}
            notes.append("Пустой C(u) после категорийного фильтра: popularity-fallback.")
        recs_pairs = [(i, s) for i, s in sorted(seen.items(), key=lambda kv: -kv[1])[:n]]
        top_names = [bundle.department_names.get(c, str(c)) for c, _ in cat_pairs[:3]]
        notes.append("NB-категории (top-K): " + ", ".join(top_names))
    elif algorithm == "a3":
        pool = candidates_from_rules(
            bundle.rules,
            set(basket),
            exclude=set(basket),
            rank_metric="lift",
            max_candidates=bundle.cfg.max_candidates,
            mode=bundle.cfg.antecedent_match,
        )
        ids = bundle.rules.match(set(basket))
        candidates_count = len(pool)
        if not pool:
            recs_pairs = [(i, 0.0) for i in bundle.top_popular if i not in set(basket)][:n]
            notes.append("Пустой C(u): сработал popularity-fallback.")
        else:
            idx = np.array(
                [bundle.item_to_idx[i] for i in pool if i in bundle.item_to_idx], dtype=np.int32
            )
            kept = [i for i in pool if i in bundle.item_to_idx]
            model = bundle.nb_per_cluster.get(cluster, bundle.nb_global)
            scores = model.score(idx, bins_row)
            span = float(scores.max() - scores.min()) if scores.size else 0.0
            rel = (scores - scores.min()) / span if span > 0 else np.ones_like(scores)
            order = np.argsort(-rel)
            recs_pairs = [(kept[j], float(rel[j])) for j in order[:n]]
            notes.append(
                "NB ранжирует только кандидатов C(u); шкала — относительный скор NB внутри C(u)."
            )
    elif algorithm == "hybrid":
        fpg = bundle.classic["fpg_pure"].recommend(basket, n=max(n * 3, 30))
        one = bundle.classic["one_r"].recommend(basket, n=max(n * 3, 30))
        recs_pairs = rrf_fuse([fpg, one], n=n, k=60.0, weights=[1.0, 0.8])
        candidates_count = int(bundle.classic["fpg_pure"].stats.get("cons_items", 0))
        notes.append("RRF объединяет FP-Growth и 1R (вес 1R = 0.8).")

    latency_ms = (time.perf_counter() - started) * 1000.0

    items: list[dict[str, Any]] = []
    max_score = max((s for _, s in recs_pairs), default=0.0) or 1.0
    for item, score in recs_pairs[:n]:
        tags: list[str] = []
        if algorithm in {"a1", "a2", "a3"}:
            rule = _best_rule(bundle, ids, basket, int(item))
            if algorithm == "a2":
                label = f"lift {score:.2f}"
                tags = ["правило", "NB-категория"]
                reason = "Правило из top-K категорий NB"
                if rule:
                    reason = (
                        f"Правило: {', '.join(rule['antecedent_names'])} → товар "
                        f"(lift {rule['lift']:.2f}, conf {rule['confidence']:.2f})"
                    )
            elif algorithm == "a3":
                label = f"скор {score:.2f}"
                tags = ["NB", "правило"]
                reason = "Наивысший относительный скор NB среди кандидатов"
                if rule:
                    reason = (
                        f"NB-скор {score:.2f} · правило {', '.join(rule['antecedent_names'])} "
                        f"(lift {rule['lift']:.2f})"
                    )
            else:
                label = f"lift {score:.2f}"
                tags = ["правило", f"кластер {cluster}"]
                reason = "Правило с максимальным lift для вашей истории"
                if rule:
                    reason = (
                        f"{', '.join(rule['antecedent_names'])} → товар "
                        f"(lift {rule['lift']:.2f}, conf {rule['confidence']:.2f})"
                    )
        elif algorithm == "fpg_pure":
            rule = _pure_fpg_rule(bundle, basket, int(item))
            label = f"lift {score:.2f}"
            tags = ["FP-Growth", "правило"]
            reason = "Ассоциативное правило с максимальным lift для корзины"
            if rule:
                reason = (
                    f"{', '.join(rule['antecedent_names'])} → товар "
                    f"(lift {rule['lift']:.2f}, conf {rule['confidence']:.2f}, "
                    f"supp {rule['support']:.3f})"
                )
        elif algorithm == "one_r":
            model = bundle.classic["one_r"]
            dept, value = model._predict_department(basket)
            dept_name = model.department_names.get(dept, str(dept))
            label = f"1R: {dept_name}"
            tags = ["1R", "раздел"]
            feature = _feature_label(bundle, model.rule.feature) if model.rule is not None else "—"
            reason = (
                f"1R: если {feature} = {value} → раздел «{dept_name}», "
                "товар популярен в разделе"
            )
        else:
            if algorithm == "popularity":
                label = f"{score * 100:.1f}% покупателей"
            elif algorithm == "user_cf":
                label = f"сходство {score:.3f}"
            elif algorithm == "item_cf":
                label = f"близость {score:.3f}"
            elif algorithm == "svd":
                label = f"фактор {score:.3f}"
            else:
                label = f"RRF {score:.4f}"
            reason, tags = _classic_reason(bundle, algorithm, basket, item)
            if algorithm == "hybrid":
                tags = ["FP-Growth", "1R", "RRF"]
                reason = "Гибрид: FP-Growth + 1R (RRF)"
        items.append(
            _item_payload(bundle, item, score / max_score if max_score else score, label, reason, tags)
        )

    gt: list[int] = []
    if profile is not None:
        gt = list(profile.next_order)
    hits = [it["id"] for it in items if it["id"] in set(gt)] if gt else []

    return RecommendResult(
        algorithm=algorithm,
        items=items,
        candidates=candidates_count,
        latency_ms=latency_ms,
        mode=mode,
        user_id=profile.user_id if profile else None,
        basket_size=len(basket),
        ground_truth=gt,
        hits=hits,
        notes=notes,
    )


def search_products(bundle: DemoBundle, query: str, limit: int = 20) -> list[dict[str, Any]]:
    q = (query or "").strip().lower()
    df = bundle.products
    if q:
        mask = (
            df["product_name"].str.lower().str.contains(q, regex=False)
            | df["aisle"].str.lower().str.contains(q, regex=False)
            | df["department"].str.lower().str.contains(q, regex=False)
        )
        sub = df[mask]
        if sub.empty:
            return []
        sub = sub.assign(_pop=sub["product_id"].map(bundle.popularity).fillna(0.0))
        sub = sub.sort_values("_pop", ascending=False).head(limit)
    else:
        ids = bundle.top_popular[:limit]
        sub = df.set_index("product_id").loc[ids].reset_index()
    return [
        {
            "id": int(r.product_id),
            "name": str(r.product_name),
            "aisle": str(r.aisle),
            "department": str(r.department),
            "popularity": round(float(bundle.popularity.get(int(r.product_id), 0.0)), 4),
        }
        for r in sub.itertuples(index=False)
    ]


def user_preview(bundle: DemoBundle, user_id: int, limit: int = 40) -> dict[str, Any]:
    profile = bundle.profiles.get(int(user_id))
    if profile is None:
        raise ValueError(f"unknown user: {user_id}")
    meta = bundle.meta
    history = [
        {"id": i, "name": meta.get(i, {}).get("name", str(i)),
         "aisle": meta.get(i, {}).get("aisle", "—")}
        for i in profile.history[:limit]
    ]
    return {
        "user_id": profile.user_id,
        "history_size": len(profile.history),
        "orders": profile.baskets,
        "cluster": profile.cluster,
        "history": history,
        "next_order_size": len(profile.next_order),
    }


def sample_users(bundle: DemoBundle, limit: int = 120, query: str = "") -> list[dict[str, Any]]:
    ids = bundle.users
    if query.strip():
        q = query.strip()
        ids = [u for u in ids if q in str(u)]
    step = max(len(ids) // limit, 1) if limit else 1
    picked = ids[::step][:limit]
    out = []
    for u in picked:
        p = bundle.profiles[u]
        out.append(
            {
                "user_id": p.user_id,
                "history_size": len(p.history),
                "orders": p.baskets,
                "cluster": p.cluster,
            }
        )
    return out


def _popularity_hit_users(bundle: DemoBundle, n: int = 10, pool: int = 400) -> list[int]:
    """Пользователи, у которых популярность попадает в следующий заказ.

    Нужны, чтобы в демо по умолчанию предлагать «показательных» пользователей
    (иначе при HitRate≈0.16 большинство демонстраций будет без подсветки).
    Сортируем по числу попаданий: у таких пользователей обычно угадывают и
    другие алгоритмы.
    """
    key = f"_pop_hit_users_{n}"
    cached = bundle.__dict__.get(key)
    if cached is not None:
        return cached
    top = [int(i) for i in bundle.top_popular[:pool]]
    scored: list[tuple[int, int]] = []
    for u in bundle.users:
        profile = bundle.profiles[u]
        if not profile.next_order:
            continue
        banned = set(profile.history)
        recs = [i for i in top if i not in banned][:n]
        hits = len(set(recs) & set(profile.next_order))
        if hits:
            scored.append((hits, u))
    scored.sort(key=lambda kv: (-kv[0], kv[1]))
    lucky = [u for _, u in scored]
    bundle.__dict__[key] = lucky
    return lucky


def lucky_users(bundle: DemoBundle, n: int = 10, limit: int = 8) -> list[dict[str, Any]]:
    lucky = _popularity_hit_users(bundle, n)
    step = max(len(lucky) // limit, 1) if lucky else 1
    out = []
    for u in lucky[::step][:limit]:
        p = bundle.profiles[u]
        out.append(
            {
                "user_id": p.user_id,
                "history_size": len(p.history),
                "orders": p.baskets,
                "cluster": p.cluster,
            }
        )
    return out


def find_demo_user(
    bundle: DemoBundle,
    algorithm: str,
    n: int = 10,
    scan_limit: int = 160,
) -> dict[str, Any]:
    """Ищет пользователя, у которого выбранный алгоритм даёт хотя бы одно попадание.

    Нужно для живой демонстрации: «покажи пользователя, где модель угадала».
    Сканируется ограниченное число пользователей, возвращается лучший вариант.
    """
    base = _popularity_hit_users(bundle, n) or bundle.users
    step = max(len(base) // scan_limit, 1) if scan_limit else 1
    candidates = base[::step][:scan_limit]

    best: dict[str, Any] | None = None
    for uid in candidates:
        try:
            res = recommend(bundle, algorithm, user_id=uid, n=n)
        except ValueError:
            continue
        hits = len(res.hits)
        if best is None or hits > best["hits"]:
            best = {"user_id": res.user_id, "hits": hits, "ground_truth": len(res.ground_truth)}
        if hits >= 2:
            break
    if best is None:
        raise ValueError("не удалось найти пользователя для демонстрации")
    return {"algorithm": algorithm, **best, "scanned": len(candidates)}


def sample_random(bundle: DemoBundle, n: int = 5, pool: int = 800) -> list[dict[str, Any]]:
    rng = np.random.default_rng()
    ids = np.array(bundle.top_popular[: min(pool, len(bundle.top_popular))], dtype=np.int64)
    if ids.size == 0:
        return []
    weights = np.array([bundle.popularity.get(int(i), 0.0) for i in ids], dtype=np.float64)
    weights = weights / weights.sum() if weights.sum() > 0 else None
    picked = rng.choice(ids, size=min(n, len(ids)), replace=False, p=weights)
    out = []
    for pid in picked:
        meta = bundle.meta.get(int(pid), {})
        out.append(
            {
                'id': int(pid),
                'name': meta.get('name', str(pid)),
                'aisle': meta.get('aisle', '-'),
                'department': meta.get('department', '-'),
                'popularity': round(float(bundle.popularity.get(int(pid), 0.0)), 4),
            }
        )
    return out


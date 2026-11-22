"""Классические рекомендательные алгоритмы (материал прошлого семестра).

Все модели обучаются только по history-части единого split (без val/test)
и умеют рекомендовать как по истории реального пользователя, так и по
произвольной корзине (списку product_id).

Реализованы:
    * Popularity   — «самое покупаемое» (baseline, не персонализирован);
    * ItemCF       — item-based коллаборативная фильтрация (косинус);
    * UserCF       — user-based коллаборативная фильтрация (косинус);
    * SVD          — латентные факторы (truncated SVD по user-item матрице).

FP-Growth/ассоциативные правила вынесены в ``src.models.rules`` и
используются архитектурами A1/A2/A3.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD

from .rank_fusion import rrf_fuse

__all__ = [
    "PopularityRecommender",
    "ItemCFRecommender",
    "UserCFRecommender",
    "SVDRecommender",
    "rrf_fuse",
]


class BaseRecommender:
    name = "base"
    title = "Base"

    def fit(self, split, products) -> "BaseRecommender":  # pragma: no cover - interface
        raise NotImplementedError

    def recommend(self, basket: list[int], n: int = 10) -> list[tuple[int, float]]:
        raise NotImplementedError


def _basket_weight(position: int, size: int) -> float:
    """Поздние позиции корзины считаем чуть важнее (порядок ввода в UI)."""
    if size <= 1:
        return 1.0
    return 0.6 + 0.8 * (position / (size - 1))


class PopularityRecommender(BaseRecommender):
    name = "popularity"
    title = "Популярность"
    kind = "classic"

    def __init__(self) -> None:
        self.ranked: list[int] = []
        self.scores: dict[int, float] = {}

    def fit(self, split, products) -> "PopularityRecommender":
        counts: dict[int, int] = {}
        for u in split.users:
            for pid in split.history_items[u]:
                counts[int(pid)] = counts.get(int(pid), 0) + 1
        n_users = max(len(split.users), 1)
        self.scores = {pid: c / n_users for pid, c in counts.items()}
        self.ranked = [pid for pid, _ in sorted(counts.items(), key=lambda kv: -kv[1])]
        return self

    def recommend(self, basket: list[int], n: int = 10) -> list[tuple[int, float]]:
        banned = {int(i) for i in basket}
        out: list[tuple[int, float]] = []
        for pid in self.ranked:
            if pid in banned:
                continue
            out.append((pid, float(self.scores.get(pid, 0.0))))
            if len(out) >= n:
                break
        return out


class ItemCFRecommender(BaseRecommender):
    name = "item_cf"
    title = "Item-based CF"
    kind = "classic"

    def __init__(self, max_items: int = 4000, top_k: int = 60) -> None:
        self.max_items = max_items
        self.top_k = top_k
        self.items: np.ndarray = np.empty(0, dtype=np.int64)
        self.item_pos: dict[int, int] = {}
        self.neighbors: np.ndarray | None = None
        self.neighbor_sims: np.ndarray | None = None
        self.popularity: np.ndarray | None = None

    def fit(self, split, products) -> "ItemCFRecommender":
        counts: dict[int, int] = {}
        for u in split.users:
            for pid in split.history_items[u]:
                counts[int(pid)] = counts.get(int(pid), 0) + 1
        hot = sorted(counts.items(), key=lambda kv: -kv[1])[: self.max_items]
        self.items = np.array([pid for pid, _ in hot], dtype=np.int64)
        self.item_pos = {int(pid): j for j, pid in enumerate(self.items)}

        rows, cols = [], []
        for ui, u in enumerate(split.users):
            for pid in split.history_items[u]:
                j = self.item_pos.get(int(pid))
                if j is not None:
                    rows.append(ui)
                    cols.append(j)
        X = sp.csr_matrix(
            (np.ones(len(rows), dtype=np.float32), (rows, cols)),
            shape=(len(split.users), len(self.items)),
        )
        X.sum_duplicates()
        X.data[:] = 1.0
        norms = np.sqrt(np.asarray(X.sum(axis=0)).ravel())
        norms[norms == 0] = 1.0
        Xn = (X @ sp.diags(1.0 / norms)).tocsr()
        sim = np.asarray((Xn.T @ Xn).todense(), dtype=np.float32)
        np.fill_diagonal(sim, 0.0)

        k = min(self.top_k, max(sim.shape[0] - 1, 1))
        self.neighbors = np.argpartition(-sim, k, axis=1)[:, :k].astype(np.int32)
        self.neighbor_sims = np.take_along_axis(sim, self.neighbors, axis=1).astype(np.float32)
        order = np.argsort(-self.neighbor_sims, axis=1)
        self.neighbors = np.take_along_axis(self.neighbors, order, axis=1)
        self.neighbor_sims = np.take_along_axis(self.neighbor_sims, order, axis=1)
        self.popularity = np.array([counts[int(pid)] for pid in self.items], dtype=np.float64)
        self._item_ids = self.items
        return self

    def recommend(self, basket: list[int], n: int = 10) -> list[tuple[int, float]]:
        if self.neighbors is None:
            return []
        banned = {int(i) for i in basket}
        size = max(len(basket), 1)
        acc: dict[int, float] = {}
        for pos, pid in enumerate(basket):
            j = self.item_pos.get(int(pid))
            if j is None:
                continue
            w = _basket_weight(pos, size)
            nbrs = self.neighbors[j]
            sims = self.neighbor_sims[j]
            for nb, sim in zip(nbrs, sims):
                if sim <= 0:
                    continue
                item = int(self._item_ids[nb])
                if item in banned:
                    continue
                acc[item] = acc.get(item, 0.0) + w * float(sim)
        ranked = sorted(acc.items(), key=lambda kv: -kv[1])[:n]
        return [(pid, score) for pid, score in ranked]


class UserCFRecommender(BaseRecommender):
    name = "user_cf"
    title = "User-based CF"
    kind = "classic"

    def __init__(self, top_users: int = 40, min_history: int = 1) -> None:
        self.top_users = top_users
        self.min_history = min_history
        self.users: np.ndarray = np.empty(0, dtype=np.int64)
        self.item_ids: np.ndarray = np.empty(0, dtype=np.int64)
        self.item_pos: dict[int, int] = {}
        self.ubinary: sp.csr_matrix | None = None
        self.sim: np.ndarray | None = None
        self.popularity: np.ndarray | None = None

    def fit(self, split, products) -> "UserCFRecommender":
        counts: dict[int, int] = {}
        for u in split.users:
            for pid in split.history_items[u]:
                counts[int(pid)] = counts.get(int(pid), 0) + 1
        self.item_ids = np.array(sorted(counts), dtype=np.int64)
        self.item_pos = {int(pid): j for j, pid in enumerate(self.item_ids)}
        self.popularity = np.array([counts[int(pid)] for pid in self.item_ids], dtype=np.float64)

        rows, cols = [], []
        user_ids = []
        for ui, u in enumerate(split.users):
            items = split.history_items[u]
            if len(items) < self.min_history:
                continue
            user_ids.append(int(u))
            for pid in items:
                j = self.item_pos.get(int(pid))
                if j is not None:
                    rows.append(ui)
                    cols.append(j)
        self.users = np.array(user_ids, dtype=np.int64)
        X = sp.csr_matrix(
            (np.ones(len(rows), dtype=np.float32), (rows, cols)),
            shape=(len(split.users), len(self.item_ids)),
        )
        X.sum_duplicates()
        X.data[:] = 1.0
        norms = np.sqrt(np.asarray(X.sum(axis=1)).ravel())
        norms[norms == 0] = 1.0
        Xn = (sp.diags(1.0 / norms) @ X).tocsr()
        self.ubinary = Xn
        sim = np.asarray((Xn @ Xn.T).todense(), dtype=np.float32)
        np.fill_diagonal(sim, 0.0)
        self.sim = sim
        return self

    def recommend(self, basket: list[int], n: int = 10) -> list[tuple[int, float]]:
        if self.ubinary is None or self.sim is None:
            return []
        banned = {int(i) for i in basket}
        size = max(len(basket), 1)
        vec = np.zeros((1, len(self.item_ids)), dtype=np.float32)
        for pos, pid in enumerate(basket):
            j = self.item_pos.get(int(pid))
            if j is not None:
                vec[0, j] += _basket_weight(pos, size)
        norm = float(np.sqrt((vec ** 2).sum()))
        if norm == 0:
            return []
        vec /= norm
        sims = np.asarray(vec @ self.ubinary.T).ravel()
        k = min(self.top_users, int((sims > 0).sum()))
        if k <= 0:
            return []
        top = np.argpartition(-sims, k - 1)[:k]
        top = top[np.argsort(-sims[top])]
        scores = np.zeros(len(self.item_ids), dtype=np.float64)
        for ui in top:
            w = float(sims[ui])
            if w <= 0:
                continue
            row = self.ubinary.getrow(int(ui))
            scores[row.indices] += w * row.data
        if len(basket):
            scores /= np.sqrt(1.0 + len(basket))
        order = np.argsort(-scores)
        out: list[tuple[int, float]] = []
        for j in order[: n * 3]:
            item = int(self.item_ids[j])
            if item in banned or scores[j] <= 0:
                continue
            out.append((item, float(scores[j])))
            if len(out) >= n:
                break
        return out


class SVDRecommender(BaseRecommender):
    name = "svd"
    title = "SVD (латентные факторы)"
    kind = "classic"

    def __init__(self, n_components: int = 64, max_items: int = 20000) -> None:
        self.n_components = n_components
        self.max_items = max_items
        self.item_ids: np.ndarray = np.empty(0, dtype=np.int64)
        self.item_pos: dict[int, int] = {}
        self.components: np.ndarray | None = None
        self.popularity: np.ndarray | None = None

    def fit(self, split, products) -> "SVDRecommender":
        counts: dict[int, int] = {}
        for u in split.users:
            for pid in split.history_items[u]:
                counts[int(pid)] = counts.get(int(pid), 0) + 1
        hot = sorted(counts.items(), key=lambda kv: -kv[1])[: self.max_items]
        self.item_ids = np.array([pid for pid, _ in hot], dtype=np.int64)
        self.item_pos = {int(pid): j for j, pid in enumerate(self.item_ids)}
        self.popularity = np.array([np.log1p(c) for _, c in hot], dtype=np.float64)

        rows, cols, vals = [], [], []
        for ui, u in enumerate(split.users):
            local: dict[int, int] = {}
            for seq in split.history_sequences[u]:
                for pid in seq:
                    local[int(pid)] = local.get(int(pid), 0) + 1
            for pid, c in local.items():
                j = self.item_pos.get(pid)
                if j is not None:
                    rows.append(ui)
                    cols.append(j)
                    vals.append(1.0 + np.log1p(c))
        X = sp.csr_matrix(
            (np.asarray(vals, dtype=np.float32), (rows, cols)),
            shape=(len(split.users), len(self.item_ids)),
        )
        k = min(self.n_components, max(2, min(X.shape) - 1))
        svd = TruncatedSVD(n_components=k, random_state=0)
        svd.fit(X)
        self.components = np.asarray(svd.components_, dtype=np.float32)
        self.singular = np.asarray(svd.singular_values_, dtype=np.float32)
        return self

    def recommend(self, basket: list[int], n: int = 10) -> list[tuple[int, float]]:
        if self.components is None:
            return []
        banned = {int(i) for i in basket}
        size = max(len(basket), 1)
        q = np.zeros(self.components.shape[0], dtype=np.float32)
        hits = 0
        for pos, pid in enumerate(basket):
            j = self.item_pos.get(int(pid))
            if j is None:
                continue
            q += _basket_weight(pos, size) * self.components[:, j]
            hits += 1
        if hits == 0:
            return []
        q /= hits
        scores = self.components.T @ q
        order = np.argsort(-scores)
        out: list[tuple[int, float]] = []
        for j in order:
            item = int(self.item_ids[j])
            if item in banned:
                continue
            out.append((item, float(scores[j])))
            if len(out) >= n:
                break
        return out

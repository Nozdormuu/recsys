"""Naive Bayes: категория (A2) и ранжирование объектов (A3).

Реализовано вручную, потому что нужны:
  * бинаризация числовых пользовательских признаков;
  * веса (сколько раз объект куплен в истории);
  * смешивание per-cluster модели с глобальной (fallback на малых кластерах);
  * скоринг только по C(u), а не по всем объектам.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Binner:
    edges: dict[str, np.ndarray]
    n_bins: int
    columns: list[str]

    @classmethod
    def fit(cls, feats: pd.DataFrame, columns: list[str], n_bins: int) -> "Binner":
        edges: dict[str, np.ndarray] = {}
        for col in columns:
            vals = feats[col].to_numpy(dtype=np.float64)
            qs = np.linspace(0, 1, n_bins + 1)[1:-1]
            e = np.unique(np.quantile(vals, qs))
            edges[col] = e
        return cls(edges=edges, n_bins=n_bins, columns=columns)

    def transform(self, feats: pd.DataFrame) -> np.ndarray:
        out = np.empty((len(feats), len(self.columns)), dtype=np.int16)
        for j, col in enumerate(self.columns):
            e = self.edges[col]
            out[:, j] = np.searchsorted(e, feats[col].to_numpy(dtype=np.float64), side="right")
        return out

    @property
    def n_features(self) -> int:
        return len(self.columns)

    def bin_count(self, j: int) -> int:
        return len(self.edges[self.columns[j]]) + 1


class CategoryNB:
    """P(категория | бины пользовательских признаков [+ cluster_id])."""

    def __init__(self, n_categories: int, n_bins_per_feature: list[int], alpha: float = 1.0):
        self.n_categories = n_categories
        self.n_bins = np.asarray(n_bins_per_feature, dtype=np.int64)
        self.alpha = alpha
        self.counts: np.ndarray | None = None
        self.log_prior: np.ndarray | None = None

    def fit(self, bins: np.ndarray, y: np.ndarray, weights: np.ndarray | None = None) -> "CategoryNB":
        w = np.ones(len(y), dtype=np.float64) if weights is None else weights.astype(np.float64)
        F = bins.shape[1]
        self.counts = np.zeros((self.n_categories, F, int(self.n_bins.max())), dtype=np.float64)
        for j in range(F):
            np.add.at(self.counts[:, j, :], (y, bins[:, j]), w)
        self.counts = self.counts[:, :, : int(self.n_bins.max())]
        class_w = np.zeros(self.n_categories, dtype=np.float64)
        np.add.at(class_w, y, w)
        self.log_prior = np.log((class_w + self.alpha) / (class_w.sum() + self.alpha * self.n_categories))
        return self

    def log_proba_row(self, row: np.ndarray) -> np.ndarray:
        assert self.counts is not None
        F = row.shape[0]
        lp = self.log_prior.copy()
        for j in range(F):
            nb = int(self.n_bins[j])
            cnt = self.counts[:, j, :nb]
            denom = cnt.sum(axis=1) + self.alpha * nb
            lp = lp + np.log((cnt[:, row[j]] + self.alpha) / denom)
        return lp

    def top_k(self, row: np.ndarray, k: int) -> list[int]:
        lp = self.log_proba_row(row)
        order = np.argsort(-lp)
        return order[:k].tolist()

    def proba(self, row: np.ndarray) -> np.ndarray:
        """Нормированные вероятности классов для одного пользователя."""
        lp = self.log_proba_row(row)
        e = np.exp(lp - lp.max())
        total = e.sum()
        return e / total if total > 0 else e


class ItemNB:
    """P(объект | бины пользовательских признаков, кластер) для C(u)."""

    def __init__(self, n_bins_per_feature: list[int], alpha: float = 1.0):
        self.n_bins = np.asarray(n_bins_per_feature, dtype=np.int64)
        self.alpha = alpha
        self.counts: np.ndarray | None = None
        self.totals: np.ndarray | None = None
        self.log_prior: np.ndarray | None = None

    def fit(
        self,
        bins: np.ndarray,
        item_idx: np.ndarray,
        n_items: int,
        weights: np.ndarray | None = None,
    ) -> "ItemNB":
        w = np.ones(len(item_idx), dtype=np.float64) if weights is None else weights.astype(np.float64)
        F = bins.shape[1]
        self.counts = np.zeros((n_items, F, int(self.n_bins.max())), dtype=np.float32)
        for j in range(F):
            np.add.at(self.counts[:, j, :], (item_idx, bins[:, j]), w.astype(np.float32))
        self.totals = self.counts.sum(axis=2)
        item_w = np.zeros(n_items, dtype=np.float64)
        np.add.at(item_w, item_idx, w)
        self.log_prior = np.log((item_w + self.alpha) / (item_w.sum() + self.alpha * n_items))
        return self

    def blend(self, cluster_model: "ItemNB", strength: float = 20.0) -> "ItemNB":
        """Смешиваем per-cluster счётчики с глобальными как Dirichlet-prior."""
        assert self.counts is not None and cluster_model.counts is not None
        blended = ItemNB(list(self.n_bins), alpha=self.alpha)
        F = self.counts.shape[1]
        prior_prob = (self.counts + self.alpha) / (self.totals[:, :, None] + self.alpha * self.n_bins[None, :, None])
        blended.counts = (cluster_model.counts + strength * prior_prob).astype(np.float32)
        blended.totals = blended.counts.sum(axis=2)
        p_item = np.exp(self.log_prior)
        blended.log_prior = np.log(
            (cluster_model.totals.sum(axis=1) + strength * p_item)
            / (cluster_model.totals.sum() + strength)
        )
        del F
        return blended

    def score(self, item_idx: np.ndarray, row: np.ndarray) -> np.ndarray:
        assert self.counts is not None
        F = row.shape[0]
        lp = self.log_prior[item_idx].copy()
        for j in range(F):
            nb = int(self.n_bins[j])
            cnt = self.counts[item_idx][:, j, :nb]
            denom = self.totals[item_idx][:, j] + self.alpha * nb
            lp = lp + np.log((cnt[:, row[j]] + self.alpha) / denom)
        return lp


def user_item_pairs(split, item_to_idx: dict[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(user_index, item_index, weight) по history для обучения ItemNB."""
    users, items, weights = [], [], []
    for ui, u in enumerate(split.users):
        counts: dict[int, int] = {}
        for seq in split.history_sequences[u]:
            for pid in seq:
                counts[pid] = counts.get(pid, 0) + 1
        for pid, c in counts.items():
            j = item_to_idx.get(pid)
            if j is not None:
                users.append(ui)
                items.append(j)
                weights.append(c)
    return (
        np.asarray(users, dtype=np.int32),
        np.asarray(items, dtype=np.int32),
        np.asarray(weights, dtype=np.float32),
    )


def user_category_pairs(split, products: pd.DataFrame, column: str = "department_id") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    item2cat = products.set_index("product_id")[column].to_dict()
    users, cats, weights = [], [], []
    for ui, u in enumerate(split.users):
        counts: dict[int, int] = {}
        for seq in split.history_sequences[u]:
            for pid in seq:
                c = item2cat.get(pid)
                if c is not None:
                    counts[int(c)] = counts.get(int(c), 0) + 1
        for c, w in counts.items():
            users.append(ui)
            cats.append(c)
            weights.append(w)
    return (
        np.asarray(users, dtype=np.int32),
        np.asarray(cats, dtype=np.int32),
        np.asarray(weights, dtype=np.float32),
    )

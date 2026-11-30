"""K-means по пользовательским признакам (роль различается по архитектурам).

A1: фильтр правил по кластеру.
A2: контекст для NB-категории.
A3: контекст для NB-ранжирования.
K-means никогда не участвует в объяснении.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from ..config import Config

log = logging.getLogger(__name__)


@dataclass
class ClusterModel:
    scaler: StandardScaler
    kmeans: KMeans
    features: list[str]
    k: int
    silhouette: float

    def predict(self, feats: pd.DataFrame) -> np.ndarray:
        X = self.scaler.transform(feats[self.features].to_numpy(dtype=np.float64))
        return self.kmeans.predict(X)

    def save(self, path) -> None:
        import joblib

        joblib.dump(self, path)

    @classmethod
    def load(cls, path) -> "ClusterModel":
        import joblib

        return joblib.load(path)


def fit_clusters(
    cfg: Config,
    feats: pd.DataFrame,
    ks: list[int] | None = None,
    sample_for_silhouette: int = 3000,
) -> ClusterModel:
    ks = ks or list(range(cfg.k_min, cfg.k_max + 1, cfg.k_step))
    cols = [c for c in feats.columns]
    X = feats[cols].to_numpy(dtype=np.float64)
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)

    rng = np.random.default_rng(cfg.seed)
    idx = rng.choice(len(Xs), size=min(sample_for_silhouette, len(Xs)), replace=False)
    best: tuple[float, int, KMeans] | None = None
    for k in ks:
        if len(Xs) <= k:
            continue
        km = KMeans(n_clusters=k, random_state=cfg.seed, n_init=10)
        labels = km.fit_predict(Xs)
        score = float(silhouette_score(Xs[idx], labels[idx])) if len(set(labels[idx])) > 1 else -1.0
        log.info("k=%d silhouette=%.4f", k, score)
        if best is None or score > best[0]:
            best = (score, k, km)
    if best is None:
        raise RuntimeError("K-means не удалось обучить: слишком мало пользователей")
    score, k, km = best
    return ClusterModel(scaler=scaler, kmeans=km, features=cols, k=k, silhouette=score)

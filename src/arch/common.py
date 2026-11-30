"""Общие строительные блоки архитектур (не модели — только склейка)."""
from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import Config
from ..models.nb import Binner


@contextmanager
def timer():
    start = time.perf_counter()
    box = {"ms": 0.0}
    try:
        yield box
    finally:
        box["ms"] = (time.perf_counter() - start) * 1000.0


def popularity_from_history(split, products: pd.DataFrame) -> dict[int, float]:
    counts: dict[int, int] = {}
    for u in split.users:
        for pid in split.history_items[u]:
            counts[pid] = counts.get(pid, 0) + 1
    n = max(len(split.users), 1)
    pop = {int(pid): c / n for pid, c in counts.items()}
    for pid in products["product_id"].to_numpy():
        pop.setdefault(int(pid), 0.0)
    return pop


def top_by_popularity(
    pop: dict[int, float], k: int, exclude: set[int] | None = None, pool: list[int] | None = None
) -> list[int]:
    banned = exclude or set()
    items = pool if pool is not None else list(pop)
    ranked = sorted((i for i in items if i not in banned), key=lambda i: -pop.get(i, 0.0))
    return ranked[:k]


@dataclass
class ItemInfo:
    frame: pd.DataFrame
    popularity_edges: np.ndarray
    history_edges: np.ndarray


def build_item_info(cfg: Config, products: pd.DataFrame, pop: dict[int, float], split) -> ItemInfo:
    hist_share: dict[int, float] = {}
    for u in split.users:
        for pid in split.history_items[u]:
            hist_share[pid] = hist_share.get(pid, 0.0) + 1.0
    n = max(len(split.users), 1)
    df = products[["product_id", "aisle_id", "department_id"]].copy()
    df["popularity"] = df["product_id"].map(lambda p: pop.get(int(p), 0.0)).astype("float64")
    df["history_share"] = df["product_id"].map(lambda p: hist_share.get(int(p), 0.0) / n).astype("float64")

    def edges(col: str) -> np.ndarray:
        qs = np.linspace(0, 1, cfg.n_bins + 1)[1:-1]
        return np.unique(np.quantile(df[col].to_numpy(), qs))

    return ItemInfo(
        frame=df.set_index("product_id"),
        popularity_edges=edges("popularity"),
        history_edges=edges("history_share"),
    )


RULE_SUPPORT_EDGES = np.array([1e-5, 5e-4, 2e-3, 1e-2, 5e-2])
RULE_CONF_EDGES = np.array([0.1, 0.2, 0.35, 0.55, 0.8])
RULE_LIFT_EDGES = np.array([1.0, 1.5, 2.5, 5.0, 10.0])
RULE_COUNT_EDGES = np.array([1, 2, 4, 8, 16])

PAIR_FEATURE_SUFFIX = [
    "item_department",
    "item_aisle",
    "item_popularity_bin",
    "item_history_share_bin",
    "item_in_history",
    "has_rule",
    "rule_support_bin",
    "rule_confidence_bin",
    "rule_lift_bin",
    "rule_count_bin",
]


@dataclass
class PairDataset:
    X: np.ndarray
    y: np.ndarray
    feature_names: list[str]
    users: np.ndarray
    items: np.ndarray
    rows: pd.DataFrame

    def __len__(self) -> int:
        return len(self.y)


def build_pair_dataset(
    cfg: Config,
    split,
    users: list[int],
    candidates: dict[int, list[int]],
    top_n: dict[int, list[int]],
    user_bins: np.ndarray,
    binner: Binner,
    item_info: ItemInfo,
    rule_metrics: dict[int, pd.DataFrame],
    max_rows: int,
    seed: int = 0,
) -> PairDataset:
    """Датасет суррогата: (пользователь, кандидат) -> попал ли в top-N."""
    n_user_feats = user_bins.shape[1]
    item_frame = item_info.frame
    pos_idx: list[int] = []
    X_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    u_parts: list[np.ndarray] = []
    i_parts: list[np.ndarray] = []

    for ui, u in enumerate(users):
        cands = candidates.get(u, [])
        if not cands:
            continue
        ranked = top_n.get(u, [])
        rank_of = {item: pos for pos, item in enumerate(ranked)}
        sub = item_frame.reindex(cands)
        rm = rule_metrics.get(u)
        if rm is not None and not rm.empty:
            rm = rm.set_index("product_id")
            rs = rm.reindex(cands)["rule_support"].fillna(0.0).to_numpy()
            rc = rm.reindex(cands)["rule_confidence"].fillna(0.0).to_numpy()
            rl = rm.reindex(cands)["rule_lift"].fillna(0.0).to_numpy()
            rn = rm.reindex(cands)["n_rules"].fillna(0.0).to_numpy()
        else:
            rs = rc = rl = rn = np.zeros(len(cands))
        hist = split.history_items[u]
        block = np.column_stack(
            [
                sub["department_id"].to_numpy(dtype=np.int16),
                sub["aisle_id"].to_numpy(dtype=np.int16),
                np.digitize(sub["popularity"].to_numpy(), item_info.popularity_edges).astype(np.int16),
                np.digitize(sub["history_share"].to_numpy(), item_info.history_edges).astype(np.int16),
                np.array([1 if i in hist else 0 for i in cands], dtype=np.int16),
                (rn > 0).astype(np.int16),
                np.digitize(rs, RULE_SUPPORT_EDGES).astype(np.int16),
                np.digitize(rc, RULE_CONF_EDGES).astype(np.int16),
                np.digitize(rl, RULE_LIFT_EDGES).astype(np.int16),
                np.digitize(rn, RULE_COUNT_EDGES).astype(np.int16),
            ]
        )
        full = np.column_stack([np.tile(user_bins[ui], (len(cands), 1)), block]).astype(np.int16)
        label = np.array([1 if rank_of.get(int(i)) is not None else 0 for i in cands], dtype=np.int8)
        X_parts.append(full)
        y_parts.append(label)
        u_parts.append(np.full(len(cands), u, dtype=np.int64))
        i_parts.append(np.asarray(cands, dtype=np.int64))

    if not X_parts:
        names = list(binner.columns) + PAIR_FEATURE_SUFFIX
        return PairDataset(
            np.empty((0, len(names)), dtype=np.int16),
            np.empty(0, dtype=np.int8),
            names,
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            pd.DataFrame(),
        )

    X = np.vstack(X_parts)
    y = np.concatenate(y_parts)
    uu = np.concatenate(u_parts)
    ii = np.concatenate(i_parts)

    if len(y) > max_rows:
        rng = np.random.default_rng(seed)
        pos = np.flatnonzero(y == 1)
        neg = np.flatnonzero(y == 0)
        keep_pos = pos if len(pos) <= max_rows // 2 else rng.choice(pos, size=max_rows // 2, replace=False)
        keep_neg = rng.choice(neg, size=min(len(neg), max_rows - len(keep_pos)), replace=False)
        keep = np.sort(np.concatenate([keep_pos, keep_neg]))
        X, y, uu, ii = X[keep], y[keep], uu[keep], ii[keep]

    names = list(binner.columns) + PAIR_FEATURE_SUFFIX
    return PairDataset(X=X, y=y, feature_names=names, users=uu, items=ii, rows=pd.DataFrame())


def user_bins_frame(binner: Binner, feats: pd.DataFrame) -> np.ndarray:
    return binner.transform(feats)

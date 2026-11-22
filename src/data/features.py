"""Пользовательские признаки — один и тот же набор для A1/A2/A3.

Считаются строго по history-заказам (без val/test), чтобы не было утечки.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import Config
from .split import SplitData

DEPT_COL = "dept_share_{}"


def build_user_features(cfg: Config, split: SplitData, products: pd.DataFrame) -> pd.DataFrame:
    op = split.history_op
    meta = split.orders_meta

    per_order = op.groupby("order_id", sort=False).agg(
        n_items=("product_id", "size"),
        n_unique=("product_id", "nunique"),
        reorder_rate=("reordered", "mean"),
        atc_mean=("add_to_cart_order", "mean"),
    )
    per_order["user_id"] = per_order.index.map(
        dict(zip(split.history_op["order_id"], split.history_op["user_id"]))
    )
    sub_meta = meta.loc[per_order.index, ["order_dow", "order_hour_of_day", "days_since_prior_order"]].copy()
    per_order = per_order.join(sub_meta)
    per_order["is_weekend"] = per_order["order_dow"].isin([0, 6]).astype("int8")

    g = per_order.groupby("user_id", sort=True)
    feats = pd.DataFrame(
        {
            "n_orders": g.size(),
            "n_items": g["n_items"].sum(),
            "avg_basket_size": g["n_items"].mean(),
            "std_basket_size": g["n_items"].std().fillna(0.0),
            "avg_unique_items": g["n_unique"].mean(),
            "reorder_rate": g["reorder_rate"].mean(),
            "avg_atc_position": g["atc_mean"].mean(),
            "mean_hour": g["order_hour_of_day"].mean(),
            "weekend_share": g["is_weekend"].mean(),
            "mean_days_since_prior": g["days_since_prior_order"].mean(),
            "max_days_since_prior": g["days_since_prior_order"].max(),
        }
    )
    feats["unique_items"] = pd.Series(
        {u: len(split.history_items[u]) for u in split.users}, dtype="int64"
    )
    feats["items_per_order"] = feats["n_items"] / feats["n_orders"]
    feats["category_diversity"] = feats["unique_items"] / feats["n_items"].clip(lower=1)
    feats["mean_days_since_prior"] = feats["mean_days_since_prior"].fillna(feats["mean_days_since_prior"].median())

    dept = products.set_index("product_id")["department_id"]
    op_dept = op[["user_id", "product_id"]].copy()
    op_dept["department_id"] = op_dept["product_id"].map(dept)
    op_dept = op_dept.dropna(subset=["department_id"])
    counts = op_dept.groupby(["user_id", "department_id"], observed=True).size().unstack(fill_value=0)
    shares = counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    shares.columns = [DEPT_COL.format(int(c)) for c in shares.columns]
    feats = feats.join(shares, how="left").fillna(0.0)
    for col in feats.columns:
        if col.startswith("dept_share_"):
            feats[col] = feats[col].astype("float32")
    feats = feats.reindex(split.users).fillna(0.0)
    feats.index.name = "user_id"
    return feats


def feature_columns(feats: pd.DataFrame) -> list[str]:
    return [c for c in feats.columns]


def basket_feature_row(
    products: pd.DataFrame,
    basket: list[int],
    template: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Признаки «псевдо-пользователя» по произвольной корзине.

    Используется онлайн-демо и алгоритмом 1R: корзина трактуется как один
    заказ, а признаки, которые из неё не выводятся (время, давность),
    берутся из ``template`` (медианы обучающей выборки).
    """
    basket = [int(i) for i in basket]
    uniq = {int(i) for i in basket}
    n = max(len(basket), 1)
    dept_of = products.set_index("product_id")["department_id"].to_dict()
    dept_counts: dict[int, int] = {}
    for pid in uniq:
        dept = dept_of.get(pid)
        if dept is not None and not pd.isna(dept):
            dept_counts[int(dept)] = dept_counts.get(int(dept), 0) + 1

    row: dict[str, float] = {
        "n_orders": 1.0,
        "n_items": float(n),
        "avg_basket_size": float(n),
        "std_basket_size": 0.0,
        "avg_unique_items": float(len(uniq)),
        "avg_atc_position": (n + 1) / 2.0,
        "weekend_share": 0.0,
        "unique_items": float(len(uniq)),
        "items_per_order": float(n),
        "category_diversity": len(uniq) / n,
    }
    if template is not None and len(template):
        base = template.iloc[0].to_dict()
    else:
        base = {}
    for col in base:
        if col not in row:
            row[col] = float(base[col])
    for col in base:
        if col.startswith(DEPT_COL.format("")):
            dept = int(col.rsplit("_", 1)[1])
            row[col] = dept_counts.get(dept, 0) / len(uniq)

    out = pd.DataFrame([row])
    if template is not None:
        out = out.reindex(columns=list(template.columns)).fillna(0.0)
    return out



def build_item_features(
    cfg: Config,
    split: SplitData,
    products: pd.DataFrame,
    popularity: dict[int, float] | None = None,
) -> pd.DataFrame:
    """Признаки объекта: категория, популярность, позиция в истории."""
    pop = popularity if popularity is not None else {}
    hist_counts: dict[int, int] = {}
    for u in split.users:
        for pid in split.history_items[u]:
            hist_counts[pid] = hist_counts.get(pid, 0) + 1
    n_users = max(len(split.users), 1)
    df = products[["product_id", "aisle_id", "department_id"]].copy()
    df["popularity"] = df["product_id"].map(lambda p: pop.get(p, 0.0)).astype("float32")
    df["history_share"] = df["product_id"].map(lambda p: hist_counts.get(p, 0) / n_users).astype("float32")
    return df.set_index("product_id")

"""Загрузка Instacart Market Basket Analysis с кэшем в parquet.

Все чтения идут через этот модуль, чтобы у A1/A2/A3 был один и тот же
датасет (одинаковые dtypes, одинаковый порядок строк).
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from ..config import Config

log = logging.getLogger(__name__)

ORDERS_DTYPES = {
    "order_id": "int32",
    "user_id": "int32",
    "eval_set": "category",
    "order_number": "int16",
    "order_dow": "int8",
    "order_hour_of_day": "int8",
    "days_since_prior_order": "float32",
}

OP_DTYPES = {
    "order_id": "int32",
    "product_id": "int32",
    "add_to_cart_order": "int16",
    "reordered": "int8",
}

PRODUCTS_DTYPES = {
    "product_id": "int32",
    "product_name": "object",
    "aisle_id": "int16",
    "department_id": "int8",
}


def _cached(cfg: Config, name: str, reader) -> pd.DataFrame:
    path = Path(cfg.cache_dir) / f"{name}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    df = reader()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return df


def load_products(cfg: Config) -> pd.DataFrame:
    def reader() -> pd.DataFrame:
        p = cfg.paths["products"]
        df = pd.read_csv(p, dtype=PRODUCTS_DTYPES)
        aisles = pd.read_csv(cfg.paths["aisles"], dtype={"aisle_id": "int16", "aisle": "object"})
        depts = pd.read_csv(
            cfg.paths["departments"], dtype={"department_id": "int8", "department": "object"}
        )
        df = df.merge(aisles, on="aisle_id", how="left").merge(depts, on="department_id", how="left")
        return df

    return _cached(cfg, "products", reader)


def load_orders(cfg: Config) -> pd.DataFrame:
    def reader() -> pd.DataFrame:
        df = pd.read_csv(cfg.paths["orders"], dtype=ORDERS_DTYPES)
        df["eval_set"] = df["eval_set"].astype("category")
        return df.sort_values(["user_id", "order_number"], kind="stable").reset_index(drop=True)

    return _cached(cfg, "orders", reader)


def load_order_products(cfg: Config, split: str = "prior") -> pd.DataFrame:
    key = cfg.paths[f"order_products_{split}"]
    name = key.stem.replace("__", "_")
    return _cached(cfg, name, lambda: pd.read_csv(key, dtype=OP_DTYPES))


def load_all(cfg: Config) -> dict[str, pd.DataFrame]:
    log.info("loading products/orders/order_products")
    return {
        "products": load_products(cfg),
        "orders": load_orders(cfg),
        "prior": load_order_products(cfg, "prior"),
        "train": load_order_products(cfg, "train"),
    }

"""Единый temporal split для A1/A2/A3.

Схема (фиксируется один раз и не меняется между архитектурами):

    history  — все prior-заказы пользователя, кроме последнего;
    val      — последний prior-заказ (валидация: подбор k, порогов);
    test     — заказ из eval_set == "train" (финальный holdout).

Пользователи с минимальной историей, не попавшие в основную когорту,
попадают в cold-start сегмент: все архитектуры обязаны иметь fallback
(в отчётах используется popularity-fallback).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import Config

log = logging.getLogger(__name__)


@dataclass
class SplitData:
    users: list[int]
    cold_users: list[int]
    history_orders: dict[int, list[int]]
    val_order: dict[int, int]
    test_order: dict[int, int]
    history_items: dict[int, set[int]]
    val_items: dict[int, set[int]]
    test_items: dict[int, set[int]]
    history_sequences: dict[int, list[set[int]]]
    history_op: pd.DataFrame
    orders_meta: pd.DataFrame

    @property
    def n_users(self) -> int:
        return len(self.users)

    def transactions(self, level: str = "user", products: pd.DataFrame | None = None) -> list[list[int]]:
        """Транзакции для FP-Growth: множество объектов на пользователя/заказ."""
        if level == "user":
            return [sorted(self.history_items[u]) for u in self.users if self.history_items[u]]
        if level == "order":
            op = self.history_op
            grouped = op.groupby("order_id", sort=False)["product_id"].agg(lambda s: sorted(set(s)))
            return [items for items in grouped.tolist() if items]
        raise ValueError(f"unknown transaction level: {level}")

    def category_transactions(
        self, products: pd.DataFrame, level: str = "user", column: str = "department_id"
    ) -> list[list[int]]:
        """Транзакции на уровне категорий (для A2: FP-Growth по категориям)."""
        item2cat = products.set_index("product_id")[column].to_dict()
        if level == "user":
            out = []
            for u in self.users:
                cats = {item2cat[i] for i in self.history_items[u] if i in item2cat}
                if cats:
                    out.append(sorted(cats))
            return out
        op = self.history_op
        cats = op["product_id"].map(item2cat)
        tmp = pd.DataFrame({"order_id": op["order_id"].to_numpy(), "cat": cats.to_numpy()})
        grouped = tmp.dropna().groupby("order_id", sort=False)["cat"].agg(lambda s: sorted(set(s)))
        return [c for c in grouped.tolist() if c]


def build_split(cfg: Config, data: dict[str, pd.DataFrame]) -> SplitData:
    orders = data["orders"]
    prior = data["prior"]
    train = data["train"]
    rng = np.random.default_rng(cfg.seed)

    orders_prior = orders[orders["eval_set"] == "prior"].sort_values(
        ["user_id", "order_number"], kind="stable"
    )
    counts = orders_prior.groupby("user_id", observed=True)["order_id"].size()
    last_order = orders_prior.groupby("user_id", observed=True)["order_id"].last()
    order2user_all = orders.set_index("order_id")["user_id"]
    train_users = set(train["order_id"].map(order2user_all).dropna().astype(int))

    eligible = counts[(counts >= cfg.min_orders_history)].index
    eligible = np.array([u for u in eligible if u in train_users], dtype=np.int64)
    if cfg.n_users and cfg.n_users < len(eligible):
        eligible = rng.choice(eligible, size=cfg.n_users, replace=False)
    eligible = np.sort(eligible)

    # В Instacart у пользователя минимум 3 prior-заказа, поэтому «пустой»
    # истории в буквальном смысле нет. Cold-start сегмент = пользователи с
    # минимальной историей, не попавшие в основную когорту.
    main_users = {int(u) for u in eligible}
    cold_all = np.array(
        [
            u
            for u in counts[counts <= cfg.cold_start_max_orders].index
            if u in train_users and int(u) not in main_users
        ],
        dtype=np.int64,
    )
    cold_users = np.sort(
        rng.choice(cold_all, size=min(len(cold_all), max(200, cfg.n_users // 20)), replace=False)
    ).tolist()

    users = eligible.tolist()
    log.info("split: %d users, %d cold-start users", len(users), len(cold_users))

    last_map = last_order.loc[users].to_dict()
    user_order_ids = orders_prior[orders_prior["user_id"].isin(users)][
        ["order_id", "user_id", "order_number"]
    ]

    history_orders: dict[int, list[int]] = {}
    val_order: dict[int, int] = {}
    for u, grp in user_order_ids.groupby("user_id", sort=False):
        ids = grp.sort_values("order_number")["order_id"].tolist()
        history_orders[int(u)] = ids[:-1]
        val_order[int(u)] = int(last_map[u])

    order2user = dict(zip(user_order_ids["order_id"].to_numpy(), user_order_ids["user_id"].to_numpy()))
    selected = set(users) | set(cold_users)
    test_order: dict[int, int] = {}
    for oid, uid in zip(train["order_id"].to_numpy(), train["order_id"].map(order2user_all).to_numpy()):
        uid = int(uid)
        if uid in selected:
            test_order[uid] = int(oid)
    cold_users = [u for u in cold_users if u in test_order]

    hist_ids = {oid for ids in history_orders.values() for oid in ids}
    log.info("filtering order_products for %d history orders", len(hist_ids))
    history_op = prior[prior["order_id"].isin(hist_ids)].copy()
    history_op["user_id"] = history_op["order_id"].map(order2user).astype("int32")

    def items_by_order(frame: pd.DataFrame) -> dict[int, set[int]]:
        return {
            int(k): set(v)
            for k, v in frame.groupby("order_id", sort=False)["product_id"].agg(set).items()
        }

    prior_items = items_by_order(prior[prior["order_id"].isin(set(val_order.values()) | hist_ids)])
    train_items = items_by_order(train[train["order_id"].isin(set(test_order.values()))])

    history_items: dict[int, set[int]] = {}
    history_sequences: dict[int, list[set[int]]] = {}
    val_items: dict[int, set[int]] = {}
    test_items: dict[int, set[int]] = {}
    for u in users:
        seq = [prior_items.get(oid, set()) for oid in history_orders[u]]
        history_sequences[u] = seq
        history_items[u] = set().union(*seq) if seq else set()
        val_items[u] = prior_items.get(val_order[u], set())
        test_items[u] = train_items.get(test_order[u], set())

    for u in cold_users:
        test_items[u] = train_items.get(test_order[u], set())

    orders_meta = orders.set_index("order_id")

    return SplitData(
        users=users,
        cold_users=cold_users,
        history_orders=history_orders,
        val_order=val_order,
        test_order=test_order,
        history_items=history_items,
        val_items=val_items,
        test_items=test_items,
        history_sequences=history_sequences,
        history_op=history_op,
        orders_meta=orders_meta,
    )

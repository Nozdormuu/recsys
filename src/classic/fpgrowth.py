"""FP-Growth «в чистом виде»: собственная реализация без mlxtend.

Реализовано с нуля:
    * построение FP-tree (префиксное дерево частых наборов);
    * рекурсивный майнинг частых наборов через conditional pattern base;
    * генерация ассоциативных правил X→Y с support / confidence / lift.

Поверх этого — рекомендатель ``PureFPGrowthRecommender``: по корзине
пользователя находит применимые правила, отранжированные по lift, и
возвращает товары из их консеквентов.

Алгоритм не использует сторонних библиотек: только ``collections`` и
``numpy``/``pandas`` для хранения результата.
"""
from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import pandas as pd

from ..config import Config, default_config
from ..models.rules import RuleSet, candidates_from_rules


class _Node:
    """Узел FP-tree."""

    __slots__ = ("item", "count", "parent", "children")

    def __init__(self, item: int | None, parent: "_Node | None") -> None:
        self.item = item
        self.count = 0
        self.parent = parent
        self.children: dict[int, "_Node"] = {}


def _build_tree(
    transactions: list[list[int]],
    min_count: int,
) -> tuple[_Node, dict[int, list[_Node]], dict[int, int], dict[int, int]]:
    counts: Counter[int] = Counter()
    for tx in transactions:
        counts.update(tx)
    frequent = {item: c for item, c in counts.items() if c >= min_count}
    order = {
        item: rank
        for rank, (item, _) in enumerate(sorted(frequent.items(), key=lambda kv: (-kv[1], kv[0])))
    }
    root = _Node(None, None)
    header: dict[int, list[_Node]] = {item: [] for item in frequent}
    for tx in transactions:
        items = sorted((i for i in tx if i in frequent), key=lambda i: order[i])
        node = root
        for item in items:
            child = node.children.get(item)
            if child is None:
                child = _Node(item, node)
                node.children[item] = child
                header[item].append(child)
            child.count += 1
            node = child
    return root, header, frequent, order


def _mine(
    header: dict[int, list[_Node]],
    order: dict[int, int],
    prefix: tuple[int, ...],
    min_count: int,
    max_len: int,
    itemsets: list[tuple[frozenset[int], int]],
) -> None:
    for item in sorted(header, key=lambda i: order[i], reverse=True):
        nodes = header[item]
        count = sum(node.count for node in nodes)
        if count < min_count:
            continue
        new_prefix = prefix + (item,)
        if len(new_prefix) <= max_len:
            itemsets.append((frozenset(new_prefix), count))
        if len(new_prefix) >= max_len:
            continue

        paths: list[tuple[list[int], int]] = []
        for node in nodes:
            path: list[int] = []
            parent = node.parent
            while parent is not None and parent.item is not None:
                path.append(parent.item)
                parent = parent.parent
            if path:
                paths.append((path, node.count))
        if not paths:
            continue

        cond_counts: Counter[int] = Counter()
        for path, cnt in paths:
            for i in path:
                cond_counts[i] += cnt
        frequent_cond = {i: c for i, c in cond_counts.items() if c >= min_count}
        if not frequent_cond:
            continue
        local_order = {i: order[i] for i in frequent_cond}

        croot = _Node(None, None)
        cheader: dict[int, list[_Node]] = {i: [] for i in frequent_cond}
        for path, cnt in paths:
            items = sorted((i for i in path if i in frequent_cond), key=lambda i: local_order[i])
            node = croot
            for i in items:
                child = node.children.get(i)
                if child is None:
                    child = _Node(i, node)
                    node.children[i] = child
                    cheader[i].append(child)
                child.count += cnt
                node = child
        _mine(cheader, local_order, new_prefix, min_count, max_len, itemsets)


def mine_frequent_itemsets(
    transactions: list[list[int]],
    min_support: float,
    max_len: int = 3,
) -> tuple[dict[frozenset[int], int], int]:
    n = len(transactions)
    if n == 0:
        return {}, 0
    min_count = max(2, int(math.ceil(min_support * n)))
    _, header, _, order = _build_tree(transactions, min_count)
    itemsets: list[tuple[frozenset[int], int]] = []
    _mine(header, order, (), min_count, max_len, itemsets)
    counts = {itemset: int(count) for itemset, count in itemsets}
    return counts, n


@dataclass
class PureFPGrowthRecommender:
    """Рекомендатель на ассоциативных правилах из собственного FP-Growth."""

    name: str = "fpg_pure"
    title: str = "FP-Growth (чистая реализация)"
    kind: str = "pure"
    cfg: Config = field(default_factory=default_config)
    max_items: int = 2000
    rules: RuleSet = field(default_factory=lambda: RuleSet(pd.DataFrame()))
    stats: dict[str, float] = field(default_factory=dict)

    def fit(self, split, products) -> "PureFPGrowthRecommender":
        started = time.perf_counter()
        counts: Counter[int] = Counter()
        for u in split.users:
            counts.update(int(i) for i in split.history_items[u])
        universe = [i for i, _ in counts.most_common(self.max_items)]
        universe_set = set(universe)
        transactions = [
            [int(i) for i in split.history_items[u] if int(i) in universe_set]
            for u in split.users
            if split.history_items[u]
        ]
        itemset_counts, n_tx = mine_frequent_itemsets(
            transactions, self.cfg.min_support, self.cfg.max_itemset_len
        )

        min_conf = self.cfg.min_confidence
        min_lift = self.cfg.min_lift
        n = max(n_tx, 1)
        rows: list[tuple] = []
        for itemset, count in itemset_counts.items():
            if len(itemset) < 2:
                continue
            support = count / n
            items = sorted(itemset)
            max_ant = min(self.cfg.max_rule_antecedent_len, len(items) - 1)
            for ant_size in range(1, max_ant + 1):
                for ant in combinations(items, ant_size):
                    ant_set = frozenset(ant)
                    cons = itemset - ant_set
                    if not cons or len(cons) > 2:
                        continue
                    ant_count = itemset_counts.get(ant_set)
                    cons_count = itemset_counts.get(frozenset(cons))
                    if not ant_count or not cons_count:
                        continue
                    confidence = count / ant_count
                    if confidence < min_conf:
                        continue
                    lift = confidence / (cons_count / n)
                    if lift < min_lift:
                        continue
                    rows.append(
                        (tuple(sorted(ant_set)), tuple(sorted(cons)), support, confidence, lift)
                    )

        rules = pd.DataFrame(rows, columns=["ant", "cons", "support", "confidence", "lift"])
        if not rules.empty:
            rules["ant_len"] = rules["ant"].map(len).astype("int8")
            rules["cons_len"] = rules["cons"].map(len).astype("int8")
            rules = rules.sort_values("lift", ascending=False).reset_index(drop=True)
        self.rules = RuleSet(rules=rules, universe=universe)
        cons_items = (
            {int(i) for cons in rules["cons"].to_numpy() for i in cons} if not rules.empty else set()
        )
        self.stats = {
            "transactions": float(n_tx),
            "universe": float(len(universe)),
            "frequent_itemsets": float(len(itemset_counts)),
            "rules": float(len(rules)),
            "cons_items": float(len(cons_items)),
            "fit_sec": round(time.perf_counter() - started, 2),
        }
        return self

    def recommend(self, basket: list[int], n: int = 10) -> list[tuple[int, float]]:
        if self.rules.rules.empty:
            return []
        order = candidates_from_rules(
            self.rules,
            set(int(i) for i in basket),
            exclude=set(int(i) for i in basket),
            rank_metric="lift",
            max_candidates=self.cfg.max_candidates,
            mode="subset",
        )
        ids = self.rules.rules
        best: dict[int, float] = {}
        matched = self.rules.match(set(int(i) for i in basket))
        if matched.size:
            sub = ids.iloc[matched]
            for cons, lift in zip(sub["cons"].to_numpy(), sub["lift"].to_numpy()):
                for item in cons:
                    item = int(item)
                    if item in basket:
                        continue
                    best[item] = max(best.get(item, 0.0), float(lift))
        ranked = [(item, best.get(item, 0.0)) for item in order]
        ranked.sort(key=lambda kv: -kv[1])
        return ranked[:n]

    def best_rule(self, basket: list[int], item: int) -> dict | None:
        """Лучшее правило, породившее товар (для объяснения в UI)."""
        if self.rules.rules.empty:
            return None
        matched = self.rules.match(set(int(i) for i in basket))
        if not matched.size:
            return None
        sub = self.rules.rules.iloc[matched]
        mask = sub["cons"].map(lambda cons: int(item) in cons)
        hits = sub[mask]
        if hits.empty:
            return None
        row = hits.sort_values("lift", ascending=False).iloc[0]
        return {
            "antecedent": [int(a) for a in row["ant"]],
            "lift": float(row["lift"]),
            "confidence": float(row["confidence"]),
            "support": float(row["support"]),
        }

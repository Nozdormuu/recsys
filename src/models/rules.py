"""FP-Growth: генерация кандидатов (A1/A2/A3).

Правила хранятся как DataFrame с колонками:
    ant (tuple), cons (tuple), support, confidence, lift, ant_len, cons_len
и индексируются по антецеденту для быстрого матчинга с историей пользователя.
"""
from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import association_rules, fpgrowth

from ..config import Config

log = logging.getLogger(__name__)


@dataclass
class RuleSet:
    rules: pd.DataFrame
    universe: list[int] = field(default_factory=list)
    single_index: dict[int, np.ndarray] = field(default_factory=dict)
    pair_index: dict[tuple[int, int], np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.rules.empty:
            return
        buckets_single: dict[int, list[int]] = {}
        buckets_pair: dict[tuple[int, int], list[int]] = {}
        for rid, ant in enumerate(self.rules["ant"].to_numpy()):
            if len(ant) == 1:
                buckets_single.setdefault(int(ant[0]), []).append(rid)
            elif len(ant) == 2:
                a, b = sorted(ant)
                buckets_pair.setdefault((int(a), int(b)), []).append(rid)
        self.single_index = {k: np.asarray(v, dtype=np.int32) for k, v in buckets_single.items()}
        self.pair_index = {k: np.asarray(v, dtype=np.int32) for k, v in buckets_pair.items()}

    @property
    def ant_items(self) -> set[int]:
        return set(self.single_index) | {i for k in self.pair_index for i in k}

    def match(self, history: set[int], mode: str = "subset") -> np.ndarray:
        """Индексы правил, применимых к истории пользователя."""
        if self.rules.empty or not history:
            return np.empty(0, dtype=np.int32)
        if mode == "intersect":
            out = [self.single_index[i] for i in history if i in self.single_index]
            if not out:
                return np.empty(0, dtype=np.int32)
            return np.unique(np.concatenate(out))
        ids = [self.single_index[i] for i in history if i in self.single_index]
        hist_restricted = sorted(history & self._pair_items)
        for a in range(len(hist_restricted)):
            for b in range(a + 1, len(hist_restricted)):
                key = (hist_restricted[a], hist_restricted[b])
                arr = self.pair_index.get(key)
                if arr is not None:
                    ids.append(arr)
        if not ids:
            return np.empty(0, dtype=np.int32)
        return np.unique(np.concatenate(ids))

    @property
    def _pair_items(self) -> set[int]:
        if not hasattr(self, "_pair_items_cache"):
            self._pair_items_cache = {i for k in self.pair_index for i in k}
        return self._pair_items_cache

    def save(self, path) -> None:
        path = Path(path)
        self.rules.to_parquet(path, index=False)
        universe_path = path.with_suffix(".universe.json")
        universe_path.write_text(json.dumps(self.universe), encoding="utf-8")

    @classmethod
    def load(cls, path) -> "RuleSet":
        path = Path(path)
        df = pd.read_parquet(path)
        df["ant"] = df["ant"].map(lambda x: tuple(int(v) for v in x))
        df["cons"] = df["cons"].map(lambda x: tuple(int(v) for v in x))
        universe: list[int] = []
        universe_path = path.with_suffix(".universe.json")
        if universe_path.exists():
            try:
                universe = [int(v) for v in json.loads(universe_path.read_text(encoding="utf-8"))]
            except (OSError, ValueError, TypeError):
                universe = []
        return cls(rules=df, universe=universe)


def _encode(transactions: list[list[int]], universe: list[int]) -> pd.DataFrame:
    item_pos = {item: j for j, item in enumerate(universe)}
    mat = np.zeros((len(transactions), len(universe)), dtype=bool)
    for i, tx in enumerate(transactions):
        for item in tx:
            j = item_pos.get(item)
            if j is not None:
                mat[i, j] = True
    return pd.DataFrame(mat, columns=universe)


def build_universe(
    transactions: list[list[int]], min_support: float, max_items: int = 6000
) -> list[int]:
    """Универсум = объекты, способные попасть в частые наборы, + cap по популярности."""
    counts: dict[int, int] = {}
    for tx in transactions:
        for item in tx:
            counts[item] = counts.get(item, 0) + 1
    threshold = max(2, int(min_support * len(transactions)))
    items = [(c, i) for i, c in counts.items() if c >= threshold]
    items.sort(reverse=True)
    if max_items and len(items) > max_items:
        items = items[:max_items]
        log.info("universe truncated to top-%d popular items", max_items)
    return sorted(i for _, i in items)


def mine_rules(
    cfg: Config,
    transactions: list[list[int]],
    min_support: float | None = None,
    min_confidence: float | None = None,
    min_lift: float | None = None,
    universe: list[int] | None = None,
    max_items: int = 6000,
) -> RuleSet:
    if not transactions:
        return RuleSet(pd.DataFrame(), [])
    ms = cfg.min_support if min_support is None else min_support
    mc = cfg.min_confidence if min_confidence is None else min_confidence
    ml = cfg.min_lift if min_lift is None else min_lift

    if universe is None:
        universe = build_universe(transactions, ms, max_items=max_items)
    if not universe:
        return RuleSet(pd.DataFrame(), [])

    hot = _encode(transactions, universe)
    freq = fpgrowth(hot, min_support=ms, use_colnames=True, max_len=cfg.max_itemset_len)
    if freq.empty:
        return RuleSet(pd.DataFrame(), universe)
    rules = association_rules(freq, metric="confidence", min_threshold=mc)
    if rules.empty:
        return RuleSet(pd.DataFrame(), universe)
    rules = rules[rules["lift"] >= ml].copy()
    rules["ant"] = rules["antecedents"].map(lambda s: tuple(sorted(int(v) for v in s)))
    rules["cons"] = rules["consequents"].map(lambda s: tuple(sorted(int(v) for v in s)))
    rules = rules[rules["ant"].map(len) <= cfg.max_rule_antecedent_len]
    rules = rules[rules["cons"].map(len) <= 2]
    rules = rules[~rules.apply(lambda r: bool(set(r["ant"]) & set(r["cons"])), axis=1)]
    rules = rules[["ant", "cons", "support", "confidence", "lift"]].reset_index(drop=True)
    rules["ant_len"] = rules["ant"].map(len).astype("int8")
    rules["cons_len"] = rules["cons"].map(len).astype("int8")
    log.info("mined %d rules from %d transactions (universe=%d)", len(rules), len(transactions), len(universe))
    return RuleSet(rules=rules, universe=universe)


def _transactions_fingerprint(transactions: list[list[int]]) -> str:
    h = hashlib.sha256()
    h.update(str(len(transactions)).encode())
    for tx in transactions:
        arr = np.asarray(sorted(int(i) for i in tx), dtype=np.int64)
        h.update(arr.tobytes())
    return h.hexdigest()


def rules_signature(
    cfg: Config,
    transactions: list[list[int]],
    min_support: float | None = None,
    min_confidence: float | None = None,
    min_lift: float | None = None,
    max_items: int = 6000,
) -> dict[str, object]:
    """Отпечаток параметров майнинга и транзакций — для валидации кэша правил."""
    return {
        "n_transactions": len(transactions),
        "transactions_sha256": _transactions_fingerprint(transactions),
        "min_support": cfg.min_support if min_support is None else min_support,
        "min_confidence": cfg.min_confidence if min_confidence is None else min_confidence,
        "min_lift": cfg.min_lift if min_lift is None else min_lift,
        "max_itemset_len": cfg.max_itemset_len,
        "max_rule_antecedent_len": cfg.max_rule_antecedent_len,
        "max_items": max_items,
    }


def load_or_mine_rules(
    cfg: Config,
    transactions: list[list[int]],
    path,
    force: bool = False,
    min_support: float | None = None,
    min_confidence: float | None = None,
    min_lift: float | None = None,
    max_items: int = 6000,
) -> RuleSet:
    """Читает правила из parquet-кэша, если он есть и совпадает подпись; иначе майнит.

    Кэш рядом с parquet хранит ``<name>.meta.json`` (сигнатура параметров и
    sha256 транзакций) и ``<name>.universe.json`` (универсум). Если подпись не
    совпала (изменились данные/пороги), правила пересчитываются заново.
    """
    path = Path(path)
    meta_path = path.with_suffix(".meta.json")
    signature = rules_signature(
        cfg,
        transactions,
        min_support=min_support,
        min_confidence=min_confidence,
        min_lift=min_lift,
        max_items=max_items,
    )
    if not force and path.exists() and meta_path.exists():
        try:
            cached = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            cached = None
        if cached == signature:
            log.info("loading cached rules %s", path)
            return RuleSet.load(path)
        log.info("cached rules %s are stale — re-mining", path)
    ruleset = mine_rules(
        cfg,
        transactions,
        min_support=min_support,
        min_confidence=min_confidence,
        min_lift=min_lift,
        max_items=max_items,
    )
    ruleset.save(path)
    meta_path.write_text(json.dumps(signature, ensure_ascii=False, indent=2), encoding="utf-8")
    return ruleset


def _rule_counts_in_transactions(ruleset: RuleSet, transactions: list[set[int]]) -> np.ndarray:
    """Сколько транзакций кластера содержат antecedent ∪ consequent каждого правила."""
    counts = np.zeros(len(ruleset.rules), dtype=np.int32)
    item_tx: dict[int, set[int]] = {}
    for ti, tx in enumerate(transactions):
        for item in tx:
            item_tx.setdefault(int(item), set()).add(ti)

    ants = ruleset.rules["ant"].to_numpy()
    cons = ruleset.rules["cons"].to_numpy()
    for rid in range(len(ruleset.rules)):
        tx_sets = [item_tx.get(int(i)) for i in ants[rid] + cons[rid]]
        if any(s is None for s in tx_sets):
            continue
        tx_sets.sort(key=len)
        common = set(tx_sets[0])
        for other in tx_sets[1:]:
            common &= other
            if not common:
                break
        counts[rid] = len(common)
    return counts


def filter_rules_per_cluster(
    cfg: Config,
    ruleset: RuleSet,
    transactions: list[list[int]],
    clusters: np.ndarray,
) -> dict[int, RuleSet]:
    """A1: фильтрация глобальных правил по поддержке внутри кластера.

    Это ровно тот шаг спецификации («отфильтровать правила по поддержке
    внутри кластера c»): правила остаются глобальными, но для каждого
    кластера оставляются только те, что реально встречаются в его
    транзакциях не реже ``min_support``. Повторный FP-Growth по кластеру
    здесь не нужен и приводил к взрывному росту числа правил.
    """
    out: dict[int, RuleSet] = {}
    if ruleset.rules.empty:
        return out
    tx_arr = list(transactions)
    for c in sorted({int(v) for v in clusters}):
        sub = [set(tx) for tx, cl in zip(tx_arr, clusters) if int(cl) == c]
        n = len(sub)
        empty = ruleset.rules.iloc[0:0].copy()
        if n == 0:
            out[c] = RuleSet(rules=empty, universe=ruleset.universe)
            continue
        min_count = max(2, int(np.ceil(cfg.min_support * n)))
        counts = _rule_counts_in_transactions(ruleset, sub)
        filtered = ruleset.rules.loc[counts >= min_count].reset_index(drop=True)
        out[c] = RuleSet(rules=filtered, universe=ruleset.universe)
        log.info(
            "cluster %d: %d -> %d rules (transactions=%d, min_count=%d)",
            c,
            len(ruleset.rules),
            len(filtered),
            n,
            min_count,
        )
    return out


def candidates_from_rules(
    ruleset: RuleSet,
    history: set[int],
    exclude: set[int] | None = None,
    rank_metric: str = "lift",
    max_candidates: int = 200,
    mode: str = "subset",
) -> list[int]:
    """Кандидаты C(u): консеквенты отфильтрованных правил, отранжированные по метрике."""
    if ruleset.rules.empty:
        return []
    ids = ruleset.match(history, mode=mode)
    if ids.size == 0:
        return []
    sub = ruleset.rules.iloc[ids]
    sub = sub.sort_values(rank_metric, ascending=False)
    banned = exclude or set()
    seen: dict[int, float] = {}
    for cons, score in zip(sub["cons"].to_numpy(), sub[rank_metric].to_numpy()):
        for item in cons:
            item = int(item)
            if item in banned or item in seen:
                continue
            seen[item] = float(score)
            if len(seen) >= max_candidates:
                return list(seen)
    return list(seen)


def rule_metrics_for_candidates(
    ruleset: RuleSet, history: set[int], items: list[int], mode: str = "subset"
) -> pd.DataFrame:
    """Лучшие support/confidence/lift правил, породивших каждого кандидата."""
    rows = []
    if ruleset.rules.empty or not items:
        return pd.DataFrame(columns=["product_id", "rule_support", "rule_confidence", "rule_lift", "n_rules"])
    ids = ruleset.match(history, mode=mode)
    if ids.size == 0:
        return pd.DataFrame(columns=["product_id", "rule_support", "rule_confidence", "rule_lift", "n_rules"])
    sub = ruleset.rules.iloc[ids]
    explode = sub.assign(product_id=[list(c) for c in sub["cons"].to_numpy()]).explode("product_id")
    explode["product_id"] = explode["product_id"].astype("int64")
    agg = explode.groupby("product_id", observed=True).agg(
        rule_support=("support", "max"),
        rule_confidence=("confidence", "max"),
        rule_lift=("lift", "max"),
        n_rules=("lift", "size"),
    )
    wanted = agg.reindex([i for i in items if i in agg.index]).reset_index()
    return wanted

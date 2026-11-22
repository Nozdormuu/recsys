"""1R «в чистом виде»: одно правило для рекомендаций.

Классический 1R (Holte, 1993) выбирает **один** признак и строит
одноуровневые правила «если признак = значение → класс». Здесь 1R
применяется как рекомендатель:

    1. для каждого пользователя целевой класс = его доминирующий раздел
       (взвешенный по числу покупок);
    2. по каждому признаку строятся правила «бин признака → раздел» и
       считается ошибка (доля неверных);
    3. выбирается признак с минимальной ошибкой;
    4. рекомендации = популярные товары предсказанного раздела, которых
       нет в корзине/истории.

Никаких сторонних ML-библиотек: только подсчёты и ``pandas``.
"""
from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..config import Config, default_config
from ..data.features import basket_feature_row, build_user_features
from ..models.nb import Binner


@dataclass
class OneRRule:
    feature: str
    feature_index: int
    bins: dict[int, int]
    default_class: int
    error: float
    accuracy: float

    def describe(
        self,
        value: int,
        names: dict[int, str] | None = None,
        feature_label: str | None = None,
    ) -> str:
        cls = self.bins.get(int(value), self.default_class)
        label = names.get(cls, str(cls)) if names else str(cls)
        feature = feature_label or self.feature
        return f"если {feature} = {int(value)} → раздел «{label}»"


@dataclass
class OneRRecommender:
    name: str = "one_r"
    title: str = "1R (чистая реализация)"
    kind: str = "pure"
    cfg: Config = field(default_factory=default_config)
    n_bins: int = 5
    binner: Binner | None = None
    feature_columns: list[str] = field(default_factory=list)
    template: pd.DataFrame | None = None
    rule: OneRRule | None = None
    department_names: dict[int, str] = field(default_factory=dict)
    department_items: dict[int, list[int]] = field(default_factory=dict)
    department_rank: list[int] = field(default_factory=list)
    stats: dict[str, float] = field(default_factory=dict)
    _products_ref: pd.DataFrame | None = None

    def fit(self, split, products) -> "OneRRecommender":
        started = time.perf_counter()
        feats = build_user_features(self.cfg, split, products)
        cols = list(feats.columns)
        binner = Binner.fit(feats, cols, self.n_bins)
        bins = binner.transform(feats)

        dept_of = products.set_index("product_id")["department_id"].to_dict()
        names = {
            int(r.department_id): str(r.department)
            for r in products.drop_duplicates("department_id")[
                ["department_id", "department"]
            ].itertuples(index=False)
        }
        item_counts: Counter[int] = Counter()
        dept_totals: Counter[int] = Counter()
        y = np.zeros(len(split.users), dtype=np.int32)
        for ui, u in enumerate(split.users):
            local: Counter[int] = Counter()
            for seq in split.history_sequences[u]:
                for pid in seq:
                    pid = int(pid)
                    item_counts[pid] += 1
                    dept = dept_of.get(pid)
                    if dept is not None and not pd.isna(dept):
                        local[int(dept)] += 1
            for dept, c in local.items():
                dept_totals[dept] += c
            y[ui] = local.most_common(1)[0][0] if local else -1

        valid = y >= 0
        classes = sorted({int(c) for c in y[valid]})
        if not classes:
            raise ValueError("1R: не удалось определить целевой раздел")
        default_class = int(Counter(int(v) for v in y[valid]).most_common(1)[0][0])

        best: OneRRule | None = None
        for j, col in enumerate(cols):
            col_bins = bins[valid, j]
            targets = y[valid]
            mapping: dict[int, Counter[int]] = {}
            for b, t in zip(col_bins, targets):
                mapping.setdefault(int(b), Counter())[int(t)] += 1
            rule_bins = {b: counter.most_common(1)[0][0] for b, counter in mapping.items()}
            correct = 0
            for b, t in zip(col_bins, targets):
                if rule_bins[int(b)] == int(t):
                    correct += 1
            accuracy = correct / max(len(targets), 1)
            candidate = OneRRule(
                feature=col,
                feature_index=j,
                bins=rule_bins,
                default_class=default_class,
                error=1.0 - accuracy,
                accuracy=accuracy,
            )
            if best is None or candidate.error < best.error - 1e-12:
                best = candidate
        assert best is not None

        department_items: dict[int, list[int]] = {}
        for dept in dept_totals:
            items = [
                pid
                for pid, d in dept_of.items()
                if d is not None and not pd.isna(d) and int(d) == int(dept)
            ]
            items.sort(key=lambda pid: -item_counts.get(int(pid), 0))
            department_items[int(dept)] = items

        template = feats.median(numeric_only=True).to_frame().T
        template = template.reindex(columns=cols).fillna(0.0)

        self._products_ref = products
        self.binner = binner
        self.feature_columns = cols
        self.template = template
        self.rule = best
        self.department_names = names
        self.department_items = department_items
        self.department_rank = [int(d) for d, _ in dept_totals.most_common()]
        self.stats = {
            "selected_feature": best.feature,
            "accuracy": round(best.accuracy, 4),
            "classes": float(len(classes)),
            "rules": float(len(best.bins)),
            "fit_sec": round(time.perf_counter() - started, 2),
        }
        return self

    def _predict_department(self, basket: list[int]) -> tuple[int, int]:
        assert self.binner is not None and self.rule is not None
        row = basket_feature_row(self._products_ref, basket, self.template)
        value = int(self.binner.transform(row)[0, self.rule.feature_index])
        dept = int(self.rule.bins.get(value, self.rule.default_class))
        return dept, value

    def recommend(self, basket: list[int], n: int = 10) -> list[tuple[int, float]]:
        if self.rule is None or self._products_ref is None:
            return []
        banned = {int(i) for i in basket}
        dept, _ = self._predict_department(basket)
        out: list[tuple[int, float]] = []
        pools: list[tuple[int, float]] = [(dept, 1.0)]
        for rank, d in enumerate(self.department_rank):
            if d == dept:
                continue
            pools.append((int(d), max(0.05, 0.5 - 0.02 * rank)))
        for d, weight in pools:
            for pid in self.department_items.get(int(d), []):
                pid = int(pid)
                if pid in banned:
                    continue
                out.append((pid, float(weight)))
                if len(out) >= n:
                    return out
        return out

    def explain(self, basket: list[int], item: int) -> dict | None:
        if self.rule is None or self._products_ref is None:
            return None
        dept, value = self._predict_department(basket)
        item_dept = self._products_ref.set_index("product_id")["department_id"].get(int(item))
        if item_dept is None or pd.isna(item_dept) or int(item_dept) != dept:
            return None
        return {
            "feature": self.rule.feature,
            "value": value,
            "department": dept,
            "department_name": self.department_names.get(dept, str(dept)),
            "accuracy": self.rule.accuracy,
        }

    def rules_text(self, max_rules: int = 12) -> list[str]:
        if self.rule is None:
            return []
        lines = []
        for value, dept in sorted(self.rule.bins.items())[:max_rules]:
            name = self.department_names.get(dept, str(dept))
            lines.append(f"если {self.rule.feature} = {value} → {name}")
        return lines

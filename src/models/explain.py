"""Суррогатные объяснители: ID3 (A1/A3) и 1R (A2).

Жёсткое правило спецификации: объяснитель НЕ участвует в генерации
и ранжировании. Он обучается на уже принятых решениях (target) и только
воспроизводит их в интерпретируемом виде.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

log = logging.getLogger(__name__)


def _entropy(counts: np.ndarray) -> float:
    total = counts.sum()
    if total == 0:
        return 0.0
    p = counts[counts > 0] / total
    return float(-(p * np.log2(p)).sum())


@dataclass
class Node:
    prediction: int
    n: int
    depth: int
    feature: int | None = None
    children: dict[int, "Node"] = field(default_factory=dict)

    @property
    def is_leaf(self) -> bool:
        return self.feature is None


class ID3Tree:
    """ID3 с многоветвевыми разбиениями по дискретным/бинаризованным признакам."""

    def __init__(
        self,
        max_depth: int = 4,
        min_samples_leaf: int = 50,
        feature_names: list[str] | None = None,
    ):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.feature_names = feature_names
        self.root: Node | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ID3Tree":
        self._n_classes = int(y.max()) + 1 if len(y) else 1
        self.root = self._grow(X, y, depth=0)
        return self

    def _majority(self, y: np.ndarray) -> int:
        return int(np.bincount(y, minlength=self._n_classes).argmax())

    def _grow(self, X: np.ndarray, y: np.ndarray, depth: int) -> Node:
        node = Node(prediction=self._majority(y), n=len(y), depth=depth)
        if depth >= self.max_depth or len(y) <= self.min_samples_leaf or len(np.unique(y)) == 1:
            return node
        base = _entropy(np.bincount(y, minlength=self._n_classes))
        best = (0.0, -1, None, None)
        for j in range(X.shape[1]):
            col = X[:, j]
            vals, inv = np.unique(col, return_inverse=True)
            if len(vals) < 2:
                continue
            counts = np.bincount(inv * self._n_classes + y, minlength=len(vals) * self._n_classes)
            counts = counts.reshape(len(vals), self._n_classes)
            sizes = counts.sum(axis=1)
            if sizes.min() < self.min_samples_leaf:
                continue
            ent = float((sizes / len(y) * np.array([_entropy(c) for c in counts])).sum())
            gain = base - ent
            if gain > best[0] + 1e-12:
                best = (gain, int(j), inv, vals)
        gain, j, inv, vals = best
        if j < 0:
            return node
        node.feature = j
        for v in np.unique(inv):
            mask = inv == v
            node.children[int(vals[v])] = self._grow(X[mask], y[mask], depth + 1)
        return node

    def _leaf_for(self, row: np.ndarray) -> Node:
        node = self.root
        while node is not None and not node.is_leaf:
            nxt = node.children.get(int(row[node.feature]))
            if nxt is None:
                break
            node = nxt
        return node

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.array([self._leaf_for(r).prediction for r in X], dtype=np.int32)

    def predict_one(self, row: np.ndarray) -> int:
        return int(self._leaf_for(row).prediction)

    def path(self, row: np.ndarray) -> list[tuple[int, int]]:
        out: list[tuple[int, int]] = []
        node = self.root
        while node is not None and not node.is_leaf:
            j = int(node.feature)
            v = int(row[j])
            out.append((j, v))
            node = node.children.get(v)
        return out

    @property
    def depth(self) -> int:
        def _d(n: Node) -> int:
            if n.is_leaf:
                return 0
            return 1 + max(_d(c) for c in n.children.values())

        return _d(self.root) if self.root else 0

    def n_leaves(self) -> int:
        def _c(n: Node) -> int:
            return 1 if n.is_leaf else sum(_c(c) for c in n.children.values())

        return _c(self.root) if self.root else 0

    def rules(self, max_rules: int = 10) -> list[str]:
        out: list[str] = []

        def _walk(n: Node, cond: list[str]) -> None:
            if len(out) >= max_rules:
                return
            if n.is_leaf:
                if cond:
                    out.append(" AND ".join(cond) + f" -> {n.prediction} (n={n.n})")
                return
            name = self.feature_names[n.feature] if self.feature_names else f"f{n.feature}"
            for v, child in sorted(n.children.items()):
                _walk(child, cond + [f"{name}={v}"])

        if self.root:
            _walk(self.root, [])
        return out


class OneR:
    """1R: одно правило на признак, выбирается признак с минимальной ошибкой."""

    def __init__(self, feature_names: list[str] | None = None):
        self.feature_names = feature_names
        self.best_feature: int | None = None
        self.mapping: dict[int, int] = {}
        self.default: int = 0
        self.error: float = 1.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "OneR":
        n_classes = int(y.max()) + 1
        self.default = int(np.bincount(y, minlength=n_classes).argmax())
        best = (1.0, -1, {})
        for j in range(X.shape[1]):
            col = X[:, j]
            vals, inv = np.unique(col, return_inverse=True)
            counts = np.bincount(inv * n_classes + y, minlength=len(vals) * n_classes).reshape(
                len(vals), n_classes
            )
            majority = counts.argmax(axis=1)
            errors = counts.sum(axis=1) - counts.max(axis=1)
            err = float(errors.sum() / len(y))
            if err < best[0] - 1e-12:
                best = (err, int(j), {int(v): int(m) for v, m in zip(vals, majority)})
        self.error, self.best_feature, self.mapping = best
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.best_feature is None:
            return np.full(len(X), self.default, dtype=np.int32)
        return np.array([self.mapping.get(int(r[self.best_feature]), self.default) for r in X], dtype=np.int32)

    def predict_one(self, row: np.ndarray) -> int:
        if self.best_feature is None:
            return self.default
        return self.mapping.get(int(row[self.best_feature]), self.default)

    @property
    def depth(self) -> int:
        return 1

    def rules(self, max_rules: int = 10) -> list[str]:
        if self.best_feature is None:
            return []
        name = self.feature_names[self.best_feature] if self.feature_names else f"f{self.best_feature}"
        items = sorted(self.mapping.items(), key=lambda kv: -kv[1])[:max_rules]
        return [f"if {name}={v} -> {c}" for v, c in items]


@dataclass
class ExplainerReport:
    name: str
    target: str
    fidelity: float
    mean_depth: float
    stability: float
    coverage: float
    n_rules: int
    sample_rules: list[str]

    def as_row(self) -> dict:
        return {
            "explainer": self.name,
            "target": self.target,
            "fidelity": self.fidelity,
            "mean_depth": self.mean_depth,
            "stability": self.stability,
            "explanation_coverage": self.coverage,
            "n_rules": self.n_rules,
        }


def evaluate_explainer(
    explainer,
    X: np.ndarray,
    y: np.ndarray,
    name: str,
    target: str,
    X_boot: list[tuple[np.ndarray, np.ndarray]] | None = None,
    max_paths: int = 5000,
) -> ExplainerReport:
    """fidelity к решению ранжировщика + глубина + стабильность путей."""
    if len(y) == 0:
        return ExplainerReport(name, target, 0.0, 0.0, 0.0, 0.0, 0, [])

    pred = explainer.predict(X)
    fidelity = float((pred == y).mean())

    if isinstance(explainer, ID3Tree):
        sample = X[np.random.default_rng(0).choice(len(X), size=min(max_paths, len(X)), replace=False)]
        depths = np.array([len(explainer.path(r)) for r in sample], dtype=np.float64)
        mean_depth = float(depths.mean())
        n_rules = explainer.n_leaves()
        coverage = float((depths > 0).mean())
    else:
        mean_depth = float(explainer.depth)
        n_rules = len(explainer.mapping)
        coverage = 1.0

    stability = float("nan")
    if X_boot:
        ref = pred
        agrees = []
        for Xb, yb in X_boot:
            clone = type(explainer)(
                **({"max_depth": explainer.max_depth, "min_samples_leaf": explainer.min_samples_leaf}
                   if isinstance(explainer, ID3Tree) else {})
            )
            clone.fit(Xb, yb)
            agrees.append(float((clone.predict(X) == ref).mean()))
        stability = float(np.mean(agrees))

    return ExplainerReport(
        name=name,
        target=target,
        fidelity=fidelity,
        mean_depth=mean_depth,
        stability=stability,
        coverage=coverage,
        n_rules=n_rules,
        sample_rules=explainer.rules(),
    )


def bootstrap_rows(
    X: np.ndarray, y: np.ndarray, n: int, seed: int = 0, sample_frac: float = 0.8
) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        idx = rng.choice(len(X), size=max(2, int(sample_frac * len(X))), replace=True)
        out.append((X[idx], y[idx]))
    return out

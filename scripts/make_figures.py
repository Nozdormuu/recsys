"""Визуализации для отчёта (РГР): графики по таблицам эксперимента.

    .venv\\Scripts\\python.exe scripts\\make_figures.py --tag smoke
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
TABLES = ROOT / "reports" / "tables"
FIGURES = ROOT / "reports" / "figures"

PALETTE = {
    "pure": "#f59e0b",
    "classic": "#0ea5b7",
    "spec": "#7c5cf0",
    "mix": "#db2777",
    "neutral": "#475569",
}
SHORT = {
    "fpg_pure": "FP-Growth (pure)",
    "one_r": "1R (pure)",
    "popularity": "Popularity",
    "item_cf": "Item-CF",
    "user_cf": "User-CF",
    "svd": "SVD",
    "hybrid": "Гибрид RRF",
    "A1": "A1",
    "A2": "A2",
    "A3": "A3",
}


def _clean(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["bottom"].set_color("#cbd5e1")
    ax.tick_params(colors="#334155", labelsize=9)
    ax.grid(axis="x", color="#e2e8f0", linewidth=0.8)
    ax.set_axisbelow(True)


def figure_benchmark(df: pd.DataFrame, n: int) -> Path:
    col = f"val_precision@{n}"
    test_col = f"test_precision@{n}"
    sub = df.sort_values(col, ascending=True)
    fig, ax = plt.subplots(figsize=(8.2, 3.9), dpi=160)
    colors = [PALETTE.get(k, PALETTE["neutral"]) for k in sub["kind"]]
    y = np.arange(len(sub))
    h = 0.38
    ax.barh(y + h / 2, sub[col], height=h, color=colors, alpha=0.95, label="validation")
    ax.barh(y - h / 2, sub[test_col], height=h, color=colors, alpha=0.45, hatch="//", label="test (holdout)")
    ax.set_yticks(y, [SHORT.get(m, m) for m in sub["model"]])
    ax.set_xlabel(f"Precision@{n}", color="#334155")
    ax.set_title(f"Precision@{n}: валидация и holdout", color="#0f172a", fontsize=11, loc="left")
    _clean(ax)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    for i, (v, t) in enumerate(zip(sub[col], sub[test_col])):
        ax.text(max(v, t) + 0.0003, i, f"{v:.4f}", va="center", fontsize=7.5, color="#334155")
    fig.tight_layout()
    out = FIGURES / "fig_benchmark_precision.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def figure_metric_set(df: pd.DataFrame, n: int) -> Path:
    metrics = [
        (f"val_precision@{n}", "Precision"),
        (f"val_recall@{n}", "Recall"),
        (f"val_map@{n}", "MAP"),
    ]
    models = ["fpg_pure", "one_r", "A1", "A2", "A3", "hybrid", "popularity", "item_cf", "user_cf", "svd"]
    sub = df[df["model"].isin(models)].set_index("model").reindex(models)
    fig, ax = plt.subplots(figsize=(10.4, 4.0), dpi=160)
    x = np.arange(len(sub))
    w = 0.26
    cmap = ["#6366f1", "#0ea5b7", "#f59e0b"]
    for i, (col, label) in enumerate(metrics):
        ax.bar(x + (i - 1) * w, sub[col], width=w, label=f"{label}@{n}", color=cmap[i])
    ax.set_xticks(x, [SHORT.get(m, m) for m in sub.index], rotation=22, ha="right")
    ax.set_title(f"Precision / Recall / MAP @{n} на валидации", color="#0f172a", fontsize=11, loc="left")
    _clean(ax)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    out = FIGURES / "fig_metrics_val.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def figure_k(df: pd.DataFrame, n: int) -> Path:
    if df.empty:
        return FIGURES / "fig_k.png"
    prec_col = next((c for c in df.columns if c.startswith("precision@")), None)
    fig, ax1 = plt.subplots(figsize=(6.2, 3.4), dpi=160)
    color = "#6366f1"
    ax1.plot(df["k"], df[prec_col], marker="o", color=color, label="Precision@N (val)")
    ax1.set_xlabel("k (K-means)", color="#334155")
    ax1.set_ylabel("Precision@N", color=color)
    ax1.tick_params(axis="y", colors=color, labelsize=9)
    ax1.tick_params(axis="x", colors="#334155", labelsize=9)
    ax1.grid(color="#e2e8f0", linewidth=0.8)
    ax1.set_axisbelow(True)
    ax2 = ax1.twinx()
    ax2.plot(df["k"], df["silhouette"], marker="s", linestyle="--", color="#0ea5b7", label="Silhouette")
    ax2.set_ylabel("Silhouette", color="#0ea5b7")
    ax2.tick_params(axis="y", colors="#0ea5b7", labelsize=9)
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)
    best = df.loc[df[prec_col].idxmax()]
    ax1.set_title(f"Подбор k: лучший k={int(best['k'])}", color="#0f172a", fontsize=11, loc="left")
    fig.tight_layout()
    out = FIGURES / "fig_k_selection.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def figure_fidelity(df: pd.DataFrame) -> Path:
    sub = df[df["model"].isin(["A1", "A2", "A3"])].copy()
    if sub.empty:
        return FIGURES / "fig_fidelity.png"
    sub["label"] = sub["model"] + " · " + sub["explainer"]
    sub = sub.sort_values("fidelity")
    fig, ax = plt.subplots(figsize=(7.4, 3.2), dpi=160)
    colors = {"A1": PALETTE["classic"], "A2": PALETTE["spec"], "A3": "#16a34a"}
    ax.barh(sub["label"], sub["fidelity"], color=[colors.get(m, "#64748b") for m in sub["model"]])
    ax.set_xlabel("fidelity", color="#334155")
    ax.set_xlim(0, 1)
    ax.set_title("Fidelity суррогатных объяснителей", color="#0f172a", fontsize=11, loc="left")
    _clean(ax)
    for i, v in enumerate(sub["fidelity"]):
        ax.text(min(v + 0.01, 0.98), i, f"{v:.3f}", va="center", fontsize=8, color="#334155")
    fig.tight_layout()
    out = FIGURES / "fig_fidelity.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def figure_cold(df: pd.DataFrame, n: int) -> Path:
    if df.empty:
        return FIGURES / "fig_cold.png"
    row = df.iloc[0]
    keys = [f"precision@{n}", f"recall@{n}", f"map@{n}", f"hit_rate@{n}"]
    labels = ["Precision", "Recall", "MAP", "HitRate"]
    values = [float(row.get(k, 0.0) or 0.0) for k in keys]
    fig, ax = plt.subplots(figsize=(5.6, 3.1), dpi=160)
    bars = ax.bar(labels, values, color=["#6366f1", "#0ea5b7", "#f59e0b", "#16a34a"])
    ax.set_title(f"Cold-start (popularity fallback), @{n}", color="#0f172a", fontsize=11, loc="left")
    _clean(ax)
    ax.grid(axis="y", color="#e2e8f0", linewidth=0.8)
    ax.grid(axis="x", visible=False)
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.002, f"{v:.4f}", ha="center", fontsize=8, color="#334155")
    fig.tight_layout()
    out = FIGURES / "fig_cold_start.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def figure_coverage(df: pd.DataFrame) -> Path:
    sub = df.sort_values("val_coverage", ascending=True)
    fig, ax = plt.subplots(figsize=(8.2, 3.2), dpi=160)
    colors = [PALETTE.get(k, PALETTE["neutral"]) for k in sub["kind"]]
    ax.barh([SHORT.get(m, m) for m in sub["model"]], sub["val_coverage"], color=colors)
    ax.set_xlabel("Coverage (доля каталога)", color="#334155")
    ax.set_title("Покрытие каталога рекомендациями", color="#0f172a", fontsize=11, loc="left")
    _clean(ax)
    fig.tight_layout()
    out = FIGURES / "fig_coverage.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="smoke")
    args = parser.parse_args()
    FIGURES.mkdir(parents=True, exist_ok=True)

    bench = pd.read_csv(TABLES / f"benchmark_{args.tag}.csv")
    k_select = pd.read_csv(TABLES / f"k_selection_{args.tag}.csv")
    expl = pd.read_csv(TABLES / f"explainers_{args.tag}.csv")
    cold = pd.read_csv(TABLES / f"cold_start_{args.tag}.csv")
    n = 10

    out = [
        figure_benchmark(bench, n),
        figure_metric_set(bench, n),
        figure_k(k_select, n),
        figure_fidelity(expl),
        figure_cold(cold, n),
        figure_coverage(bench),
    ]
    for p in out:
        print("saved", p)


if __name__ == "__main__":
    main()

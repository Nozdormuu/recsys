"""Полный эксперимент: A1 / A2 / A3 + baseline + ablation на одном split.

Запуск:
    .venv\\Scripts\\python.exe run_experiments.py                 # полный
    .venv\\Scripts\\python.exe run_experiments.py --smoke         # быстрый смоук
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.arch.a1 import run_a1  # noqa: E402
from src.arch.a2 import run_a2  # noqa: E402
from src.arch.a3 import _fit_nb_models, build_a3_candidates, run_a3  # noqa: E402
from src.arch.common import (  # noqa: E402
    build_item_info,
    popularity_from_history,
    timer,
    top_by_popularity,
)
from src.baselines import (  # noqa: E402
    ablation_fp_only,
    baseline_popularity,
    baseline_random,
    nb_full_catalog,
)
from src.config import ARTIFACTS_DIR, Config, REPORTS_DIR, default_config  # noqa: E402
from src.data.features import build_user_features  # noqa: E402
from src.data.loader import load_all  # noqa: E402
from src.data.split import build_split  # noqa: E402
from src.evaluation.extra import (  # noqa: E402
    candidate_size_stats,
    cold_start_report,
    empty_candidates_share,
    sparsity_stats,
)
from src.evaluation.metrics import evaluate_recommendations, precision_at_n  # noqa: E402
from src.models.cluster import fit_clusters  # noqa: E402
from src.models.nb import Binner  # noqa: E402
from src.models.rules import (  # noqa: E402
    candidates_from_rules,
    load_or_mine_rules,
    rule_metrics_for_candidates,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("run")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true", help="малый прогон для проверки пайплайна")
    p.add_argument("--n-users", type=int, default=None)
    p.add_argument("--n", type=int, default=None, help="N рекомендаций")
    p.add_argument("--no-ablations", action="store_true")
    p.add_argument("--tag", type=str, default=None, help="суффикс артефактов")
    p.add_argument("--rerun-rules", action="store_true", help="игнорировать кэш правил и перемайнить")
    return p.parse_args()


def smoke_config(cfg: Config) -> Config:
    return replace(
        cfg,
        n_users=1200,
        min_support=0.01,
        min_confidence=0.1,
        max_candidates=80,
        k_min=3,
        k_max=5,
        explainer_train_rows=25000,
        stability_bootstrap=2,
        top_k_categories=5,
        k_step=1,
    )


def select_k(
    cfg: Config,
    split,
    feats,
    user_bins,
    clusters_candidates: dict[int, list[int]],
    global_rules,
    products,
    user_idx_sample: list[int],
    ks: list[int],
) -> tuple[int, pd.DataFrame]:
    """Подбор k на валидации: A3-ранжирование NB для подвыборки пользователей."""
    rows = []
    best = (-1.0, ks[0])
    val_targets = split.val_items
    for k in ks:
        with timer() as t:
            model = fit_clusters(cfg, feats, ks=[k])
            clusters = model.predict(feats)
            nb_items = sorted(products["product_id"].astype(int).tolist())
            item_to_idx = {pid: i for i, pid in enumerate(nb_items)}
            global_nb, per_cluster, bins_used = _fit_nb_models(
                cfg, split, user_bins, clusters, nb_items, item_to_idx, "per_cluster"
            )
            recs: dict[int, list[int]] = {}
            for ui in user_idx_sample:
                u = split.users[ui]
                pool = clusters_candidates[u]
                if not pool:
                    continue
                idx = np.array([item_to_idx[i] for i in pool if i in item_to_idx], dtype=np.int32)
                kept = [i for i in pool if i in item_to_idx]
                if idx.size == 0:
                    continue
                m = per_cluster.get(int(clusters[ui]), global_nb)
                order = np.argsort(-m.score(idx, bins_used[ui]))
                recs[u] = [kept[j] for j in order[: cfg.n_recommendations]]
        p = precision_at_n(recs, val_targets, [split.users[i] for i in user_idx_sample], cfg.n_recommendations)
        rows.append(
            {
                "k": k,
                f"precision@{cfg.n_recommendations}_val": round(p, 5),
                "silhouette": round(model.silhouette, 4),
                "ms": round(t["ms"], 1),
            }
        )
        log.info("k=%d val precision@%d=%.5f (%.0f ms)", k, cfg.n_recommendations, p, t["ms"])
        if p > best[0]:
            best = (p, k)
    return best[1], pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    cfg = default_config()
    if args.smoke:
        cfg = smoke_config(cfg)
    if args.n_users:
        cfg = replace(cfg, n_users=args.n_users)
    if args.n:
        cfg = replace(cfg, n_recommendations=args.n)
    tag = args.tag or ("smoke" if args.smoke else f"n{cfg.n_users}_N{cfg.n_recommendations}")
    started = time.time()
    log.info("config: %s", cfg)

    data = load_all(cfg)
    split = build_split(cfg, data)
    products = data["products"]
    n = cfg.n_recommendations

    feats = build_user_features(cfg, split, products)
    binner = Binner.fit(feats, list(feats.columns), cfg.n_bins)
    user_bins = binner.transform(feats)
    item_info = build_item_info(cfg, products, popularity_from_history(split, products), split)
    log.info("user features: %d users x %d cols", len(feats), feats.shape[1])

    with timer() as t_rules:
        global_rules = load_or_mine_rules(
            cfg,
            split.transactions(cfg.transaction_level),
            ARTIFACTS_DIR / f"rules_{tag}.parquet",
            force=args.rerun_rules,
        )
    log.info("global rules: %d in %.1f s", len(global_rules.rules), t_rules["ms"] / 1000)

    rng = np.random.default_rng(cfg.seed)
    explainer_users = sorted(
        rng.choice(split.users, size=min(len(split.users), 2500), replace=False).tolist()
    )

    val_candidates: dict[int, list[int]] = {}
    for u in split.users:
        hist = split.history_items[u]
        val_candidates[u] = candidates_from_rules(
            global_rules,
            hist,
            exclude=hist,
            rank_metric="lift",
            max_candidates=cfg.max_candidates,
            mode=cfg.antecedent_match,
        )

    ks = list(range(cfg.k_min, cfg.k_max + 1, cfg.k_step))
    sample_idx = sorted(rng.choice(len(split.users), size=min(len(split.users), 1500), replace=False).tolist())
    best_k, k_table = select_k(cfg, split, feats, user_bins, val_candidates, global_rules, products, sample_idx, ks)

    cluster_model = fit_clusters(cfg, feats, ks=[best_k])
    clusters = cluster_model.predict(feats)
    log.info("final K-means: k=%d", best_k)

    results = {}
    results["A1"] = run_a1(
        cfg, split, products, user_bins, binner, clusters, item_info, global_rules, explainer_users
    )
    results["A2"] = run_a2(
        cfg, split, products, feats, user_bins, binner, clusters, item_info, global_rules, explainer_users
    )
    a3_candidates = build_a3_candidates(
        cfg, split, global_rules, explainer_users, precomputed_cands=val_candidates
    )
    results["A3"] = run_a3(
        cfg, split, products, feats, user_bins, binner, clusters, item_info, global_rules, explainer_users,
        precomputed=a3_candidates,
    )

    results["baseline_popularity"] = baseline_popularity(cfg, split, products)
    results["baseline_random"] = baseline_random(cfg, split, products)

    if not args.no_ablations:
        results["A1_no_kmeans"] = run_a1(
            cfg, split, products, user_bins, binner, np.zeros_like(clusters), item_info, global_rules, explainer_users
        )
        results["A1_no_kmeans"].name = "A1_no_kmeans"
        cfg_full = replace(cfg, top_k_categories=len(products["department_id"].dropna().unique()))
        results["A2_no_nb_filter"] = run_a2(
            cfg_full, split, products, feats, user_bins, binner, clusters, item_info, global_rules, explainer_users
        )
        results["A2_no_nb_filter"].name = "A2_no_nb_filter"
        results["A2_no_kmeans"] = run_a2(
            cfg, split, products, feats, user_bins, binner, np.zeros_like(clusters), item_info, global_rules, explainer_users
        )
        results["A2_no_kmeans"].name = "A2_no_kmeans"
        results["A3_no_kmeans"] = run_a3(
            cfg, split, products, feats, user_bins, binner, clusters, item_info, global_rules, explainer_users,
            nb_mode="global", precomputed=a3_candidates,
        )
        results["A3_no_kmeans"].name = "A3_no_kmeans"
        results["A3_cluster_feature"] = run_a3(
            cfg, split, products, feats, user_bins, binner, clusters, item_info, global_rules, explainer_users,
            nb_mode="cluster_feature", precomputed=a3_candidates,
        )
        results["A3_cluster_feature"].name = "A3_cluster_feature"
        results["ablation_fp_lift_only"] = ablation_fp_only(cfg, split, global_rules)
        nb_items = sorted(products["product_id"].astype(int).tolist())
        global_nb, _, _ = _fit_nb_models(
            cfg, split, user_bins, clusters, nb_items, {p: i for i, p in enumerate(nb_items)}, "global"
        )
        results["A3_no_fp"] = nb_full_catalog(
            cfg, split, products, user_bins, {p: i for i, p in enumerate(nb_items)}, global_nb
        )

    rows_val, rows_test, rows_extra, rows_explain = [], [], [], []
    catalog = int(products["product_id"].nunique())
    for name, res in results.items():
        rows_val.append(evaluate_recommendations(name, res.top_n, split.val_items, split.users, catalog, n))
        rows_test.append(evaluate_recommendations(name, res.top_n, split.test_items, split.users, catalog, n))
        extra = {
            "model": name,
            "latency_ms": round(res.latency_ms, 1),
            "per_user_ms": round(res.latency_ms / max(len(split.users), 1), 3),
            "empty_cu_share": round(empty_candidates_share(res.candidates, split.users), 4),
            "fallback_share": round(res.fallback_users / max(len(split.users), 1), 4),
            **candidate_size_stats(res.candidates, split.users),
        }
        rows_extra.append(extra)
        for rep in res.explainers:
            row = rep.as_row()
            row["model"] = name
            rows_explain.append(row)

    pop_for_cold = popularity_from_history(split, products)
    cold_recs = {u: top_by_popularity(pop_for_cold, n) for u in split.cold_users}
    cold = cold_start_report(
        "popularity_fallback", cold_recs, split.test_items, split.cold_users, catalog, n
    )

    df_val = pd.DataFrame(rows_val).sort_values(f"precision@{n}", ascending=False)
    df_test = pd.DataFrame(rows_test).sort_values(f"precision@{n}", ascending=False)
    df_extra = pd.DataFrame(rows_extra)
    df_explain = pd.DataFrame(rows_explain)
    df_sparsity = pd.DataFrame([sparsity_stats(split)])

    tables = cfg.tables_dir
    df_val.to_csv(tables / f"val_metrics_{tag}.csv", index=False)
    df_test.to_csv(tables / f"test_metrics_{tag}.csv", index=False)
    df_extra.to_csv(tables / f"extra_metrics_{tag}.csv", index=False)
    df_explain.to_csv(tables / f"explainers_{tag}.csv", index=False)
    k_table.to_csv(tables / f"k_selection_{tag}.csv", index=False)
    df_sparsity.to_csv(tables / f"sparsity_{tag}.csv", index=False)
    pd.DataFrame([cold]).to_csv(tables / f"cold_start_{tag}.csv", index=False)

    cluster_model.save(ARTIFACTS_DIR / f"kmeans_{tag}.joblib")

    recs_out = []
    for name, res in results.items():
        for u, items in res.top_n.items():
            recs_out.append({"model": name, "user_id": u, "items": " ".join(str(i) for i in items)})
    pd.DataFrame(recs_out).to_parquet(ARTIFACTS_DIR / f"topn_{tag}.parquet", index=False)

    report = build_report(cfg, tag, df_val, df_test, df_extra, df_explain, k_table, cold, split, len(global_rules.rules))
    (REPORTS_DIR / f"report_{tag}.md").write_text(report, encoding="utf-8")

    meta = {
        "tag": tag,
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in cfg.__dict__.items()},
        "n_users": len(split.users),
        "n_cold_users": len(split.cold_users),
        "best_k": best_k,
        "n_rules": int(len(global_rules.rules)),
        "elapsed_sec": round(time.time() - started, 1),
    }
    (ARTIFACTS_DIR / f"run_meta_{tag}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    log.info("done in %.1f s; tables in %s", time.time() - started, tables)


def _md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def build_report(
    cfg: Config,
    tag: str,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    df_extra: pd.DataFrame,
    df_explain: pd.DataFrame,
    k_table: pd.DataFrame,
    cold: dict,
    split,
    n_rules: int,
) -> str:
    n = cfg.n_recommendations
    main = df_val[df_val["model"].isin(["A1", "A2", "A3"])]
    metrics_cols = ["model", f"precision@{n}", f"recall@{n}", f"map@{n}", f"hit_rate@{n}", "coverage", "n_users"]
    parts = [
        f"# Отчёт эксперимента `{tag}`\n",
        "## Конфигурация\n",
        f"- users: **{len(split.users)}**, cold-start users: **{len(split.cold_users)}**",
        f"- N = {n}, seed = {cfg.seed}, split: history / last prior (val) / train (test)",
        f"- FP-Growth: support>={cfg.min_support}, confidence>={cfg.min_confidence}, lift>={cfg.min_lift}, "
        f"max_itemset_len={cfg.max_itemset_len}, уровень транзакций = `{cfg.transaction_level}`",
        f"- правил всего: **{n_rules}**",
        f"- K-means: k выбирается на валидации, финальный k = {k_table.loc[k_table[f'precision@{n}_val'].idxmax(), 'k'] if len(k_table) else 'n/a'}",
        "",
        "## Подбор k (валидация)\n",
        _md(k_table),
        "",
        "### Сравнение A1 / A2 / A3 — валидация (последний prior-заказ)\n",
        _md(main[metrics_cols]),
        "",
        "### Сравнение A1 / A2 / A3 — test (holdout, eval_set=train)\n",
        _md(df_test[df_test['model'].isin(['A1', 'A2', 'A3'])][metrics_cols]),
        "",
        "### Все модели — валидация\n",
        _md(df_val),
        "",
        "### Дополнительные метрики (latency, пустые C(u), размер пула)\n",
        _md(df_extra),
        "",
        "### Объяснители (fidelity, глубина, стабильность)\n",
        _md(df_explain),
        "",
        "### Cold-start (fallback = популярность для всех архитектур)\n",
        _md(pd.DataFrame([cold])),
        "",
        _conclusions(cfg, df_val, df_test, df_extra, df_explain, cold),
    ]
    return "\n".join(parts)


def _get_row(df: pd.DataFrame, model: str) -> pd.Series | None:
    sub = df[df["model"] == model]
    return sub.iloc[0] if len(sub) else None


def _conclusions(
    cfg: Config,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    df_extra: pd.DataFrame,
    df_explain: pd.DataFrame,
    cold: dict,
) -> str:
    n = cfg.n_recommendations
    p, r, m = f"precision@{n}", f"recall@{n}", f"map@{n}"
    lines = ["### Выводы\n"]

    arch_val = df_val[df_val["model"].isin(["A1", "A2", "A3"])].sort_values(p, ascending=False)
    arch_test = df_test[df_test["model"].isin(["A1", "A2", "A3"])].sort_values(p, ascending=False)
    if len(arch_val):
        best = arch_val.iloc[0]
        lines.append(
            f"- Лучшая архитектура на валидации: **{best['model']}** "
            f"(Precision@{n}={best[p]:.5f}, MAP@{n}={best[m]:.5f}, Coverage={best['coverage']:.5f})."
        )
    if len(arch_test):
        best_t = arch_test.iloc[0]
        lines.append(
            f"- Лучшая архитектура на test-holdout: **{best_t['model']}** "
            f"(Precision@{n}={best_t[p]:.5f}, MAP@{n}={best_t[m]:.5f})."
        )

    a1, a3 = _get_row(df_val, "A1"), _get_row(df_val, "A3")
    if a1 is not None and a3 is not None:
        dp = float(a3[p]) - float(a1[p])
        dm = float(a3[m]) - float(a1[m])
        verdict = "выигрывает" if dp > 0 else "не выигрывает"
        lines.append(
            f"- A3 против A1 на валидации: ΔPrecision@{n}={dp:+.5f}, ΔMAP@{n}={dm:+.5f} — A3 {verdict} у базовой."
        )

    a2 = _get_row(df_val, "A2")
    if a2 is not None and a3 is not None:
        dp2 = float(a3[p]) - float(a2[p])
        dr2 = float(a3[r]) - float(a2[r])
        lines.append(
            f"- A3 против A2: ΔPrecision@{n}={dp2:+.5f}, ΔRecall@{n}={dr2:+.5f} — "
            "жёсткий категорийный фильтр A2 ограничивает recall/coverage."
        )

    pop = _get_row(df_val, "baseline_popularity")
    if pop is not None and a3 is not None:
        diff = float(a3[p]) - float(pop[p])
        lines.append(
            f"- Популярностный baseline на валидации даёт Precision@{n}={float(pop[p]):.5f} "
            f"(Δ к A3 = {diff:+.5f}); это сильный ориентир, который стоит сравнивать с A3."
        )

    id3 = df_explain[(df_explain["model"] == "A3") & (df_explain["explainer"] == "ID3")]
    if len(id3):
        row = id3.iloc[0]
        stab = row["stability"]
        stab_txt = "n/a" if pd.isna(stab) else f"{float(stab):.3f}"
        lines.append(
            f"- ID3 в A3: fidelity={float(row['fidelity']):.3f}, глубина={float(row['mean_depth']):.2f}, "
            f"стабильность={stab_txt}, покрытие объяснений={float(row['explanation_coverage']):.2f}."
        )

    lat = df_extra[df_extra["model"].isin(["A1", "A2", "A3"])]
    if len(lat):
        parts = [f"{r['model']}={float(r['latency_ms']) / 1000:.1f} с" for _, r in lat.iterrows()]
        lines.append(f"- Полная latency (майнинг + ранжирование + объяснители): {', '.join(parts)}.")

    if cold.get("n_users"):
        lines.append(
            f"- Cold-start ({cold['n_users']} пользователей с минимальной историей): "
            f"popularity-fallback Precision@{n}={cold.get(f'precision@{n}', 0.0):.4f}, "
            f"Recall@{n}={cold.get(f'recall@{n}', 0.0):.4f}."
        )
    else:
        lines.append("- Cold-start сегмент в данном прогоне пуст.")

    a3_best_val = len(arch_val) and arch_val.iloc[0]["model"] == "A3"
    a3_best_test = len(arch_test) and arch_test.iloc[0]["model"] == "A3"
    lines += ["", "### Рекомендация\n"]
    if a3_best_val and a3_best_test:
        lines.append(
            "Целевой архитектурой выбирается **A3**: FP-Growth генерирует C(u), K-means задаёт контекст, "
            "Naive Bayes единолично ранжирует, ID3 объясняет. A1 остаётся базовой/fallback-архитектурой, "
            "A2 — experimental/reference-веткой."
        )
    elif a3_best_val or a3_best_test:
        lines.append(
            "**A3** лидирует не на всех разбиениях. Перед продом её нужно дообучить/откалибровать "
            "(порог support, размер C(u), сглаживание NB), сохранив A1 как fallback, а A2 — как reference."
        )
    else:
        lines.append(
            "По текущим метрикам **A3 не превосходит A1** на выбранном split. Целевой остаётся **A1** "
            "(контроль/fallback), A2 — experimental/reference, A3 откладывается до дообучения."
        )
    return "\n".join(lines)



if __name__ == "__main__":
    main()

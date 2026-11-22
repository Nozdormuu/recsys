# Результаты запусков и примеры работы

Сформировано: 2026-11-22 12:48 · тег прогона: `smoke`

Этот файл собирается командой `python scripts/make_results_doc.py --tag smoke` из артефактов эксперимента и демо-бандла.

---

## 1. Конфигурация прогона

| Параметр | Значение |
|---|---|
| Пользователей в когорте | 1 200 |
| Cold-start пользователей | 200 |
| Товаров в каталоге | 49 688 |
| Разделов (departments) | 21 |
| Правил FP-Growth для A1/A2/A3 | 208 181 |
| Кластеров K-means | 3 |
| Silhouette | 0.0702 |
| Seed | 42 |
| N рекомендаций | 10 |
| min_support / min_confidence / min_lift | 0.01 / 0.1 / 1.0 |
| max_candidates | 80 |
| top_k_categories (A2) | 5 |
| Уровень транзакций | `user` |

Split: `history` — все prior-заказы, кроме последнего; `val` — последний prior-заказ; `test` — заказ из `eval_set=train` (holdout).

Разреженность: в среднем 62.12 товаров в истории (медиана 45.0), 10.2 товаров в целевом заказе.

### Исходный датасет (полный Instacart)

| Файл | Строк | Сущностей |
|---|---|---|
| `orders.csv` | 3 421 083 заказов | 206 209 пользователей |
| `order_products__prior.csv` | 32 434 489 позиций | 3 214 874 prior-заказов |
| `order_products__train.csv` | 1 384 617 позиций | 131 209 заказов `eval_set=train` |
| `products.csv` | 49 688 товаров | 21 разделов |

Когорта прогона `smoke` — подвыборка 1 200 пользователей из 206 209 (фиксируется seed’ом).

---

## 2. Алгоритмы

### Алгоритмы курса в чистом виде (собственная реализация, без mlxtend/sklearn)

**FP-Growth (чистая реализация)** — Своё FP-tree и ассоциативные правила

- Идея: Алгоритм прошлого семестра в чистом виде: собственная реализация FP-tree и майнинга частых наборов, без сторонних библиотек. Рекомендации — товары из консеквентов применимых правил, отсортированные по lift.
- Формула: `X→Y: support, confidence, lift; C(u) = cons(X→Y), X ⊆ basket`

**1R (чистая реализация)** — Одно правило по одному признаку

- Идея: Алгоритм прошлого семестра в чистом виде: 1R выбирает один пользовательский признак и строит одноуровневые правила «bin → доминирующий раздел». Рекомендации — популярные товары предсказанного раздела.
- Формула: `выбрать признак с min(error); «если признак = bin → раздел»`


### Архитектуры из спецификации

**A1 — правила + кластер** — FP-Growth + K-means + lift правил

- Идея: Контрольная архитектура: глобальные правила, отфильтрованные по поддержке в кластере пользователя; финально ранжирует lift/confidence правил, ID3 объясняет.
- Формула: `C(u) = cons(X→Y), X ⊆ history, поддержка в кластере c(u)`

**A2 — категория NB + правила** — Naive Bayes по категориям фильтрует правила

- Идея: Experimental/reference: NB предсказывает top-K категорий, правила жёстко фильтруются по ним, финально решает lift; 1R объясняет выбор категории.
- Формула: `P(dept | признаки, cluster) → top-K → lift правил`

**A3 — правила + NB-ранжирование** — FP-Growth кандидаты, NB ранжирует, ID3 объясняет

- Идея: Целевая архитектура: FP-Growth только генерирует C(u), K-means даёт контекст, Naive Bayes — единственный финальный ранжировщик, ID3 объясняет ранжирование.
- Формула: `P(item | bins(user), cluster) внутри C(u)`


### Гибрид

**Гибрид FP-Growth + 1R** — RRF: правила + одно правило

- Идея: Объединение двух алгоритмов курса через Reciprocal Rank Fusion: ассоциативные правила (FP-Growth) и категорийное правило (1R).
- Формула: `score = Σ_m 1/(60 + rank_m(item))`


### Дополнительные baseline (не из задания)

**Популярность** — Топ самых покупаемых товаров (baseline)

- Идея: Не персонализирован. Базовая линия, с которой сравнивают все остальные модели.
- Формула: `score(i) = users_with_i / N_users`

**Item-based CF** — Доп. baseline: похожие товары

- Идея: Дополнительный baseline (не из задания): коллаборативная фильтрация по товарам. Оставлен для сравнения с алгоритмами курса.
- Формула: `score(j) = Σ_{i∈basket} cos(i, j), cos = (i·j)/(‖i‖‖j‖)`

**User-based CF** — Доп. baseline: похожие пользователи

- Идея: Дополнительный baseline (не из задания): коллаборативная фильтрация по пользователям.
- Формула: `score(j) = Σ_{v∈Neighbors} sim(v, basket)·[j∈v]`

**SVD (латентные факторы)** — Доп. baseline: скрытые факторы

- Идея: Дополнительный baseline (не из задания): усечённое SVD матрицы покупок.
- Формула: `X ≈ U·Σ·Vᵀ, score = V·(Vᵀ·basket)`


### Собственный FP-Growth — параметры обучения

- транзакций: 1200, универсум: 2000, частых наборов: 54010, правил: 208431, уникальных консеквентов: 387, время обучения: 6.35 с.

### Собственный 1R — параметры обучения

- выбранный признак: `dept_share_4`, accuracy: 0.6567, классов: 17, правил: 5, время обучения: 1.4 с.

Одноуровневые правила 1R:

- `если dept_share_4 = 0 → beverages`
- `если dept_share_4 = 1 → dairy eggs`
- `если dept_share_4 = 2 → produce`
- `если dept_share_4 = 3 → produce`
- `если dept_share_4 = 4 → produce`

---

## 3. Как устроен код: что откуда берётся

### 3.1. Поток данных

```
датасеты/*.csv
   |  src/data/loader.py            кэш -> artifacts/cache/*.parquet
   v
src/data/split.py                  history / val / test, cold-start
   |
   +-> src/data/features.py       признаки пользователей и корзины
   +-> src/models/cluster.py      K-means по признакам
   +-> src/models/nb.py           Binner + Naive Bayes
   +-> src/models/rules.py        FP-Growth (mlxtend) для A1/A2/A3
   +-> src/classic/fpgrowth.py    собственный FP-Growth
   |   src/classic/one_r.py       1R
   |   src/classic/recommenders.py popularity / Item-CF / User-CF / SVD
   v
src/arch/a1.py, a2.py, a3.py       архитектуры -> src/arch/base.ArchResult
src/baselines.py                   baseline/ablation -> ArchResult
   v
run_experiments.py                 -> reports/tables/*.csv, reports/report_<tag>.md,
                                      artifacts/rules_*.parquet, artifacts/kmeans_*.joblib,
                                      artifacts/topn_*.parquet, artifacts/run_meta_*.json
scripts/benchmark_all.py           -> reports/tables/benchmark_<tag>.csv
scripts/make_figures.py            -> reports/figures/*.png
src/demo/bundle.py                 -> artifacts/ui_bundle_<tag>.joblib
ui/server.py + ui/static/*         -> веб-интерфейс
```

### 3.2. Файлы: роль, вход и выход

| Файл | Что делает | Откуда читает | Что отдаёт |
|---|---|---|---|
| `src/config.py` | единая конфигурация прогона (seed, N, пороги, пути) | env-переменные `RECSYS_*`, `artifacts/run_meta_<tag>.json` | `Config` для всех модулей |
| `src/data/loader.py` | загрузка CSV Instacart с кэшем | `датасеты/*.csv` | DataFrame'ы products/orders/prior/train + `artifacts/cache/*.parquet` |
| `src/data/split.py` | единый temporal split и cold-start | orders, prior, train из loader | `SplitData`: users, history/val/test, транзакции |
| `src/data/features.py` | признаки пользователя и корзины | split + products | таблица признаков, `basket_feature_row` |
| `src/models/rules.py` | FP-Growth (mlxtend), фильтрация правил по кластеру | транзакции split, `Config` | `RuleSet`, кандидаты C(u), метрики правил |
| `src/models/cluster.py` | K-means по пользовательским признакам | признаки пользователей | `ClusterModel` + метки кластеров |
| `src/models/nb.py` | бинаризация и Naive Bayes (товары, категории) | признаки, история пользователей | `Binner`, `ItemNB`, `CategoryNB` |
| `src/models/explain.py` | суррогатные объяснители ID3 и 1R | пара-датасет (пользователь, кандидат) | `ExplainerReport` (fidelity, глубина, стабильность) |
| `src/arch/common.py` | популярность, item-info, пара-датасет, таймер | split, products, binner, метрики правил | `ItemInfo`, `PairDataset`, `top_by_popularity` |
| `src/arch/a1.py` | A1: правила + кластер + ID3 | split, правила, K-means, признаки | `ArchResult` с top-N и объяснителями |
| `src/arch/a2.py` | A2: NB-категория + правила + 1R | split, правила, K-means, признаки | `ArchResult` |
| `src/arch/a3.py` | A3: правила + NB-ранжирование + ID3 | split, правила, K-means, признаки | `ArchResult` |
| `src/classic/fpgrowth.py` | FP-Growth в чистом виде (FP-tree, правила) | транзакции split, `Config` | правила + рекомендации по корзине |
| `src/classic/one_r.py` | 1R в чистом виде (одно правило) | признаки, история, products | правило «bin -> раздел» + рекомендации |
| `src/classic/recommenders.py` | Popularity, Item-CF, User-CF, SVD (baseline) | история пользователей, products | рекомендации по корзине |
| `src/classic/rank_fusion.py` | Reciprocal Rank Fusion | два ранжирования | объединённый top-N |
| `src/baselines.py` | baseline/ablation-ветки | split, правила, NB | `ArchResult` |
| `src/evaluation/metrics.py` | Precision/Recall/MAP/HitRate/Coverage | рекомендации, целевые заказы | строки метрик |
| `src/evaluation/extra.py` | пустые C(u), cold-start, разреженность | кандидаты, split | дополнительные метрики |
| `run_experiments.py` | единый эксперимент и сборка отчёта | всё выше + `Config` | `reports/tables/*.csv`, `reports/report_<tag>.md`, артефакты |
| `scripts/benchmark_all.py` | единый бенчмарк всех моделей | split, `src/classic/*`, `artifacts/topn_<tag>.parquet` | `reports/tables/benchmark_<tag>.csv` |
| `scripts/build_demo_bundle.py` | сборка демо-бандла | артефакты + split + признаки | `artifacts/ui_bundle_<tag>.joblib` |
| `scripts/make_figures.py` | графики для отчёта | `reports/tables/*.csv` | `reports/figures/fig_*.png` |
| `scripts/make_results_doc.py` | этот текстовый файл | артефакты, таблицы, демо-бандл | `docs/RESULTS.md` |
| `src/demo/bundle.py` | демо-бандл: модели и профили пользователей | артефакты, `Config` | `DemoBundle` (кэш в `artifacts/ui_bundle_<tag>.joblib`) |
| `src/demo/service.py` | онлайн-рекомендации для UI | `DemoBundle` | JSON-результаты: товары, причины, попадания |
| `ui/server.py` | HTTP-сервер и JSON API | `DemoBundle`, `reports/tables/*.csv` | HTTP-ответы |
| `ui/static/*` | интерфейс (HTML/CSS/JS) | `/api/*` | страница Демо/Сравнение |

### 3.3. Артефакты и кто их читает

| Артефакт | Кто пишет | Кто читает |
|---|---|---|
| `artifacts/cache/*.parquet` | `src/data/loader.py` | `src/data/loader.py`, `split.py` |
| `artifacts/rules_<tag>.parquet` | `run_experiments.py` | `src/demo/bundle.py`, `scripts/benchmark_all.py` |
| `artifacts/kmeans_<tag>.joblib` | `run_experiments.py` | `src/demo/bundle.py` |
| `artifacts/topn_<tag>.parquet` | `run_experiments.py` | `scripts/benchmark_all.py` |
| `artifacts/run_meta_<tag>.json` | `run_experiments.py` | `src/demo/bundle.config_from_meta`, `scripts/*` |
| `artifacts/ui_bundle_<tag>.joblib` | `src/demo/bundle.py` | `ui/server.py` |
| `reports/tables/benchmark_<tag>.csv` | `scripts/benchmark_all.py` | `ui/server.py` (вкладка Сравнение) |
| `reports/tables/*_metrics_<tag>.csv` | `run_experiments.py` | `ui/server.py`, `scripts/make_figures.py` |
| `docs/RESULTS.md` | `scripts/make_results_doc.py` | человек (отчётность) |

---

## 4. Обучение моделей: на каких данных

Все модели обучаются **только на `history`** (prior-заказы пользователя без последнего). `val` (последний prior-заказ) используется лишь для подбора `k` K-means, `test` (заказ из `eval_set=train`) — только для метрик и подсветки попаданий. Объяснители обучаются на выходах самой модели, а не на истинных заказах.

> **Важно про путаницу названий.** Файл `order_products__train.csv` — это
> **не** обучающая выборка для нас, хотя в исходном датасете Kaggle он так
> называется. У Kaggle «train» — это заказы с известным ответом (последний
> заказ пользователя), а «prior» — предыстория. В нашем проекте обучение
> идёт по `prior`, а «train»-файл нужен только для оценки.

**Соответствие файлов датасета и ролей в проекте:**

| Что | Откуда берётся | Роль |
|---|---|---|
| **Обучение** | `order_products__prior.csv` → `history` = все prior-заказы пользователя, кроме последнего | на этом обучаются все модели |
| `val` | последний prior-заказ | только подбор `k` K-means |
| `test` | `order_products__train.csv` (`eval_set == "train"`) | только метрики и подсветка попаданий |
| `eval_set == "test"` (75 000 пользователей без меток) | — | не используется |

То есть `order_products__train.csv` нужен лишь чтобы отобрать пользователей
и взять из него «следующий заказ» как ground truth; ни один параметр модели
на нём не подбирается (в коде — `src/data/split.py`, `data["train"]` идёт
только в `test_order`/`test_items`).

### 4.1. Сколько данных видит обучение

| Часть split | Что это | Объём в прогоне |
|---|---|---|
| `history` | все prior-заказы, кроме последнего | 18 302 заказов |
| `val` | последний prior-заказ (только подбор k) | 1 200 заказов |
| `test` | заказ из `eval_set=train` (только оценка) | 1 200 заказов |
| cold-start | пользователи с минимальной историей | 200 пользователей |

Пользовательских признаков: **35** (все считаются по `history`), после бинаризации — матрица `1 200×35` при `n_bins=5`.

### 4.2. Что и на чём обучается

| Модель / этап | Данные обучения | Результат в этом прогоне |
|---|---|---|
| Пользовательские признаки (`src/data/features.py`) | `history` | 35 признаков на 1 200 пользователей |
| Бинаризатор (`src/models/nb.py`) | признаки пользователей, квантильные границы | 5 бинов на признак |
| FP-Growth для A1/A2/A3 (`src/models/rules.py`) | транзакции «пользователь → товары истории» | правил: 208 181, universe 1 205 товаров |
| Маска правил по кластеру для A1 | глобальные правила + транзакции каждого кластера | кластер 0: 103 321, кластер 1: 208 158, кластер 2: 6 066 |
| K-means (`src/models/cluster.py`) | 35 признаков; `k` перебирается на `val` | `k=3`, silhouette 0.0702 |
| Item-NB для A3 (`src/models/nb.py`) | пары (пользователь, товар) с весами из истории | товаров: 1 500, per-cluster NB: [0, 2] |
| Category-NB для A2 (`src/models/nb.py`) | пары (пользователь, раздел) с весами из истории | категорий: 21, top-5 |
| Собственный FP-Growth (`src/classic/fpgrowth.py`) | транзакции истории, универсум популярных товаров | наборов: 54 010 → правил: 208 431, 6.35 с |
| Собственный 1R (`src/classic/one_r.py`) | признаки + метка «доминирующий раздел истории» | признак `dept_share_4`, accuracy 0.6567, правил: 5 |
| Объяснители ID3/1R (`src/models/explain.py`) | пары (пользователь, кандидат), метка = «попал в top-N модели» | ID3 глубина ≤4, лист ≥50, до 25 000 строк, bootstrap=2 |
| Popularity (`src/classic/recommenders.py`) | частота товара в истории | товаров в рейтинге: 49 688 |
| Item-CF | бинарная матрица «пользователь × товар» из истории | товаров: 4 000, top-60 соседей |
| User-CF | корзины пользователей из истории | пользователей: 1 200, top-40 соседей |
| SVD | взвешенная матрица «пользователь × товар» из истории | факторов: 64, товаров: 16 288 |
| Гибрид FP-Growth + 1R | не обучается (RRF) | объединение двух ранжирований |
| Cold-start | не обучается | popularity-fallback на `test` cold-пользователей |

### 4.3. Порядок запуска

1. Загрузка CSV → кэш `artifacts/cache/*.parquet`.
2. Построение split `history / val / test` и cold-start сегмента.
3. Признаки пользователей → бинаризация.
4. Майнинг глобальных правил FP-Growth по `history`.
5. Перебор `k` K-means на `val` (Precision@N).
6. Финальный K-means, Item-NB, Category-NB.
7. A1/A2/A3 по всем пользователям → top-N и объяснители.
8. Baseline/ablation и метрики на `val`/`test`, сохранение таблиц и артефактов.
9. `scripts/benchmark_all.py` обучает собственные FP-Growth, 1R и baseline на `history` и добавляет их в единую таблицу.

Демо (`src/demo/bundle.py`) не переобучает архитектуры: читает сохранённые правила и K-means, строит признаки и NB по `history` для онлайн-скоринга корзины, обучает собственные FP-Growth/1R и baseline, кэширует всё в `artifacts/ui_bundle_<tag>.joblib`.

---

## 5. Метрики рекомендаций

| model | kind | val_precision@10 | val_recall@10 | val_map@10 | val_hit_rate@10 | val_coverage | test_precision@10 | test_map@10 | latency_ms |
|---|---|---|---|---|---|---|---|---|---|
| user_cf | classic | 0.01927 | 0.01554 | 0.00943 | 0.11750 | 0.00618 | 0.02690 | 0.01243 | 4518.5 |
| item_cf | classic | 0.01708 | 0.01648 | 0.00803 | 0.13583 | 0.02045 | 0.02208 | 0.01151 | 4187.3 |
| popularity | classic | 0.01733 | 0.01709 | 0.00867 | 0.14167 | 0.00091 | 0.02108 | 0.01158 | 27.6 |
| A3 | spec | 0.01708 | 0.01642 | 0.00756 | 0.12917 | 0.00539 | 0.02089 | 0.01150 | 62064.5 |
| svd | classic | 0.01625 | 0.01643 | 0.00876 | 0.14083 | 0.01004 | 0.01875 | 0.01033 | 1823.5 |
| A1 | spec | 0.01308 | 0.01204 | 0.00554 | 0.10250 | 0.00481 | 0.01569 | 0.00626 | 53581.0 |
| one_r | pure | 0.01383 | 0.01321 | 0.00636 | 0.11083 | 0.00149 | 0.01492 | 0.00803 | 29663.9 |
| hybrid | mix | 0.00875 | 0.00771 | 0.00450 | 0.07750 | 0.00576 | 0.01242 | 0.00638 | 100583.1 |
| fpg_pure | pure | 0.00933 | 0.00730 | 0.00348 | 0.07583 | 0.00555 | 0.01239 | 0.00465 | 70919.2 |
| A2 | spec | 0.00840 | 0.00753 | 0.00376 | 0.07333 | 0.00622 | 0.01133 | 0.00484 | 99309.3 |

`kind`: pure — алгоритмы курса; spec — архитектуры A1/A2/A3; mix — гибрид; classic — дополнительные baseline. Latency для A1/A2/A3 включает полный цикл обучения и объяснителей, для остальных — инференс по всем пользователям.

## 6. Объяснители (A1/A2/A3)

| model | explainer | target | fidelity | mean_depth | stability | explanation_coverage | n_rules |
|---|---|---|---|---|---|---|---|
| A1 | ID3 | top-N правил (A1) | 0.72204 | 3.74680 | 0.87882 | 1.00000 | 200 |
| A1 | 1R (ablation) | top-N правил (A1) | 0.66680 | 1.00000 | 1.00000 | 1.00000 | 6 |
| A2 | 1R | NB-категория (A2) | 0.43750 | 1.00000 | 0.90000 | 1.00000 | 5 |
| A2 | ID3 (ablation) | NB-категория (A2) | 0.45167 | 1.60083 | 0.54542 | 1.00000 | 12 |
| A2 | ID3 (pair ablation) | top-N правил после категорийного фильтра (A2) | 0.77880 | 3.77180 | nan | 1.00000 | 192 |
| A3 | ID3 | NB-ранжирование (A3) | 0.73360 | 3.78820 | 0.93848 | 1.00000 | 205 |
| A3 | 1R (ablation) | NB-ранжирование (A3) | 0.70820 | 1.00000 | 0.99906 | 1.00000 | 55 |

## 7. Подбор k для K-means (валидация)

| k | precision@10_val | silhouette | ms |
|---|---|---|---|
| 3.00000 | 0.01708 | 0.07020 | 2443.10000 |
| 4.00000 | 0.01650 | 0.07880 | 2385.00000 |
| 5.00000 | 0.01675 | 0.05550 | 2629.00000 |

## 8. Cold-start (popularity-fallback)

| model | precision@10 | recall@10 | map@10 | hit_rate@10 | coverage | n_users |
|---|---|---|---|---|---|---|
| popularity_fallback [cold-start] | 0.05600 | 0.06366 | 0.04074 | 0.39500 | 0.00020 | 200 |

## 9. Дополнительные метрики

| model | latency_ms | per_user_ms | empty_cu_share | fallback_share | cand_mean | cand_p50 | cand_p90 |
|---|---|---|---|---|---|---|---|
| A1 | 53581.0 | 44.7 | 0.00000 | 0.05080 | 69.1 | 80.0 | 80.0 |
| A2 | 99309.3 | 82.8 | 0.00000 | 0.07500 | 62.3 | 80.0 | 80.0 |
| A3 | 62064.5 | 51.7 | 0.01830 | 0.01830 | 73.0 | 80.0 | 80.0 |
| baseline_popularity | 6953.2 | 5.8 | 0.00000 | 0.00000 | 80.0 | 80.0 | 80.0 |

---

## 10. Примеры работы: корзина из 5 товаров

Корзина: **Banana**, **Organic Strawberries**, **Bag of Organic Bananas**, **Organic Baby Spinach**, **Large Lemon**.

#### FP-Growth (чистая реализация)

Кандидатов в пуле: **387**, latency: **101.8 мс**.

- Своя реализация FP-Growth: 54010 частых наборов → 208431 правил (Python, без mlxtend).

| # | Товар | Раздел | Скор | Причина |
|---|---|---|---|---|
| 1 | Organic Orzo | dry goods pasta | lift 5.59 | Organic Baby Spinach, Banana → товар (lift 5.59, conf 0.11, supp 0.013) |
| 2 | Air Chilled Organic Boneless Skinless Chicken Breasts | meat seafood | lift 5.54 | Organic Baby Spinach, Large Lemon → товар (lift 5.54, conf 0.11, supp 0.010) |
| 3 | Organic Shredded Carrots | produce | lift 5.47 | Organic Baby Spinach, Large Lemon → товар (lift 5.47, conf 0.15, supp 0.014) |
| 4 | Organic Sliced Peaches | frozen | lift 5.44 | Bag of Organic Bananas, Organic Baby Spinach → товар (lift 5.44, conf 0.16, supp 0.019) |
| 5 | Unrefined Virgin Coconut Oil | pantry | lift 5.31 | Organic Baby Spinach, Large Lemon → товар (lift 5.31, conf 0.17, supp 0.016) |

#### 1R (чистая реализация)

Кандидатов в пуле: **1684**, latency: **121.3 мс**.

- 1R выбрал признак: доля раздела «produce» (accuracy 0.657); если доля раздела «produce» = 4 → раздел «produce».

| # | Товар | Раздел | Скор | Причина |
|---|---|---|---|---|
| 1 | Organic Hass Avocado | produce | 1R: produce | 1R: если доля раздела «produce» = 4 → раздел «produce», товар популярен в разделе |
| 2 | Organic Avocado | produce | 1R: produce | 1R: если доля раздела «produce» = 4 → раздел «produce», товар популярен в разделе |
| 3 | Limes | produce | 1R: produce | 1R: если доля раздела «produce» = 4 → раздел «produce», товар популярен в разделе |
| 4 | Organic Yellow Onion | produce | 1R: produce | 1R: если доля раздела «produce» = 4 → раздел «produce», товар популярен в разделе |
| 5 | Organic Raspberries | produce | 1R: produce | 1R: если доля раздела «produce» = 4 → раздел «produce», товар популярен в разделе |

#### Гибрид FP-Growth + 1R

Кандидатов в пуле: **387**, latency: **41.3 мс**.

- RRF объединяет FP-Growth и 1R (вес 1R = 0.8).

| # | Товар | Раздел | Скор | Причина |
|---|---|---|---|---|
| 1 | Organic Orzo | dry goods pasta | RRF 0.0164 | Гибрид: FP-Growth + 1R (RRF) |
| 2 | Air Chilled Organic Boneless Skinless Chicken Breasts | meat seafood | RRF 0.0161 | Гибрид: FP-Growth + 1R (RRF) |
| 3 | Organic Shredded Carrots | produce | RRF 0.0159 | Гибрид: FP-Growth + 1R (RRF) |
| 4 | Organic Sliced Peaches | frozen | RRF 0.0156 | Гибрид: FP-Growth + 1R (RRF) |
| 5 | Unrefined Virgin Coconut Oil | pantry | RRF 0.0154 | Гибрид: FP-Growth + 1R (RRF) |

#### A1 — правила + кластер

Кандидатов в пуле: **80**, latency: **14.8 мс**.


| # | Товар | Раздел | Скор | Причина |
|---|---|---|---|---|
| 1 | Organic Ginger Root | produce | lift 3.59 | Organic Baby Spinach, Large Lemon → товар (lift 3.59, conf 0.39) |
| 2 | Organic Red Onion | produce | lift 3.44 | Organic Strawberries, Large Lemon → товар (lift 3.44, conf 0.41) |
| 3 | Broccoli Crown | produce | lift 3.38 | Large Lemon → товар (lift 3.38, conf 0.12) |
| 4 | Limes | produce | lift 3.38 | Large Lemon → товар (lift 3.38, conf 0.12) |
| 5 | No Salt Added Black Beans | canned goods | lift 3.38 | Organic Baby Spinach, Banana → товар (lift 3.38, conf 0.23) |

#### A2 — категория NB + правила

Кандидатов в пуле: **80**, latency: **45.5 мс**.

- NB-категории (top-K): alcohol, produce, beverages

| # | Товар | Раздел | Скор | Причина |
|---|---|---|---|---|
| 1 | Organic Shredded Carrots | produce | lift 5.47 | Правило: Organic Baby Spinach, Large Lemon → товар (lift 5.47, conf 0.15) |
| 2 | Fresh Mozzarella Ball | dairy eggs | lift 5.31 | Правило: Organic Baby Spinach, Large Lemon → товар (lift 5.31, conf 0.12) |
| 3 | Total 2% All Natural Low Fat 2% Milkfat Greek Strained Yogurt | dairy eggs | lift 5.10 | Правило: Organic Baby Spinach, Large Lemon → товар (lift 5.10, conf 0.11) |
| 4 | Organic Italian Salad | produce | lift 4.96 | Правило: Bag of Organic Bananas, Large Lemon → товар (lift 4.96, conf 0.14) |
| 5 | Goat Cheese Crumbles | dairy eggs | lift 4.90 | Правило: Organic Baby Spinach, Large Lemon → товар (lift 4.90, conf 0.16) |

#### A3 — правила + NB-ранжирование

Кандидатов в пуле: **80**, latency: **13.8 мс**.

- NB ранжирует только кандидатов C(u); шкала — относительный скор NB внутри C(u).

| # | Товар | Раздел | Скор | Причина |
|---|---|---|---|---|
| 1 | Blood Oranges | produce | скор 1.00 | NB-скор 1.00 · правило Bag of Organic Bananas, Banana (lift 4.17) |
| 2 | Organic Banana | produce | скор 0.91 | NB-скор 0.91 · правило Bag of Organic Bananas, Large Lemon (lift 3.99) |
| 3 | I Heart Baby Kale | produce | скор 0.86 | NB-скор 0.86 · правило Organic Baby Spinach, Large Lemon (lift 3.83) |
| 4 | Organic Lacinato (Dinosaur) Kale | produce | скор 0.78 | NB-скор 0.78 · правило Bag of Organic Bananas, Large Lemon (lift 3.79) |
| 5 | Seedless Small Watermelon | produce | скор 0.74 | NB-скор 0.74 · правило Bag of Organic Bananas, Banana (lift 4.61) |

#### Популярность

Кандидатов в пуле: **49688**, latency: **19.5 мс**.

- Popularity не персонализирован — это базовая линия.

| # | Товар | Раздел | Скор | Причина |
|---|---|---|---|---|
| 1 | Organic Hass Avocado | produce | 21.2% покупателей | Один из самых покупаемых товаров раздела «produce» |
| 2 | Organic Avocado | produce | 20.2% покупателей | Один из самых покупаемых товаров раздела «produce» |
| 3 | Limes | produce | 20.1% покупателей | Один из самых покупаемых товаров раздела «produce» |
| 4 | Strawberries | produce | 18.2% покупателей | Один из самых покупаемых товаров раздела «produce» |
| 5 | Organic Yellow Onion | produce | 17.0% покупателей | Один из самых покупаемых товаров раздела «produce» |

#### Item-based CF

Кандидатов в пуле: **49688**, latency: **19.7 мс**.


| # | Товар | Раздел | Скор | Причина |
|---|---|---|---|---|
| 1 | Organic Hass Avocado | produce | близость 2.107 | Часто покупают вместе с: Bag of Organic Bananas, Organic Strawberries |
| 2 | Organic Yellow Onion | produce | близость 2.069 | Часто покупают вместе с: Organic Strawberries, Organic Baby Spinach |
| 3 | Limes | produce | близость 2.055 | Часто покупают вместе с: Large Lemon, Banana |
| 4 | Organic Garlic | produce | близость 2.028 | Часто покупают вместе с: Organic Baby Spinach, Organic Strawberries |
| 5 | Organic Avocado | produce | близость 1.880 | Часто покупают вместе с: Banana, Organic Baby Spinach |

#### User-based CF

Кандидатов в пуле: **49688**, latency: **25.1 мс**.


| # | Товар | Раздел | Скор | Причина |
|---|---|---|---|---|
| 1 | Organic Avocado | produce | сходство 0.157 | Покупали пользователи со схожими корзинами |
| 2 | Organic Grape Tomatoes | produce | сходство 0.148 | Покупали пользователи со схожими корзинами |
| 3 | Organic Blueberries | produce | сходство 0.141 | Покупали пользователи со схожими корзинами |
| 4 | Strawberries | produce | сходство 0.139 | Покупали пользователи со схожими корзинами |
| 5 | Organic Red Onion | produce | сходство 0.134 | Покупали пользователи со схожими корзинами |

#### SVD (латентные факторы)

Кандидатов в пуле: **49688**, latency: **18.1 мс**.


| # | Товар | Раздел | Скор | Причина |
|---|---|---|---|---|
| 1 | Organic Blueberries | produce | фактор 0.030 | Близок к вашей корзине в латентном пространстве |
| 2 | Organic Hass Avocado | produce | фактор 0.030 | Близок к вашей корзине в латентном пространстве |
| 3 | Organic Red Bell Pepper | produce | фактор 0.025 | Близок к вашей корзине в латентном пространстве |
| 4 | Organic Yellow Onion | produce | фактор 0.024 | Близок к вашей корзине в латентном пространстве |
| 5 | Broccoli Crown | produce | фактор 0.023 | Близок к вашей корзине в латентном пространстве |

---

## 11. Примеры работы: реальный пользователь (с попаданиями)

Для каждого алгоритма автоматически подбирается пользователь, на котором алгоритм угадал хотя бы один товар следующего заказа (который модель не видела).

#### 1R (чистая реализация) — пользователь #24253

История: 12 товаров; следующий заказ: 28 товаров; попаданий: **3**. Latency: 49.0 мс.

| # | Товар | Скор | Попадание |
|---|---|---|---|
| 1 | Bag of Organic Bananas | 1R: produce |  |
| 2 | Organic Strawberries | 1R: produce | ✅ |
| 3 | Organic Baby Spinach | 1R: produce |  |
| 4 | Organic Hass Avocado | 1R: produce |  |
| 5 | Organic Avocado | 1R: produce |  |
| 6 | Large Lemon | 1R: produce | ✅ |
| 7 | Limes | 1R: produce | ✅ |
| 8 | Organic Yellow Onion | 1R: produce |  |
| 9 | Organic Raspberries | 1R: produce |  |
| 10 | Organic Garlic | 1R: produce |  |

#### FP-Growth (чистая реализация) — пользователь #24253

История: 12 товаров; следующий заказ: 28 товаров; попаданий: **2**. Latency: 2.9 мс.

| # | Товар | Скор | Попадание |
|---|---|---|---|
| 1 | Organic Peeled Whole Baby Carrots | lift 8.75 |  |
| 2 | Organic Small Bunch Celery | lift 8.75 | ✅ |
| 3 | Organic Strawberries | lift 7.41 | ✅ |
| 4 | Organic Baby Broccoli | lift 7.41 |  |
| 5 | Apple Honeycrisp Organic | lift 7.41 |  |
| 6 | Organic Cilantro | lift 7.41 |  |
| 7 | Organic Grape Tomatoes | lift 6.96 |  |
| 8 | Organic Ginger Root | lift 6.96 |  |
| 9 | Organic Garnet Sweet Potato (Yam) | lift 6.84 |  |
| 10 | Organic Italian Parsley Bunch | lift 6.80 |  |

#### Гибрид FP-Growth + 1R — пользователь #24253

История: 12 товаров; следующий заказ: 28 товаров; попаданий: **2**. Latency: 23.6 мс.

| # | Товар | Скор | Попадание |
|---|---|---|---|
| 1 | Organic Strawberries | RRF 0.0288 | ✅ |
| 2 | Apple Honeycrisp Organic | RRF 0.0265 |  |
| 3 | Bag of Organic Bananas | RRF 0.0259 |  |
| 4 | Organic Hass Avocado | RRF 0.0258 |  |
| 5 | Limes | RRF 0.0255 | ✅ |
| 6 | Organic Grape Tomatoes | RRF 0.0251 |  |
| 7 | Organic Raspberries | RRF 0.0248 |  |
| 8 | Organic Baby Spinach | RRF 0.0247 |  |
| 9 | Organic Yellow Onion | RRF 0.0241 |  |
| 10 | Organic Avocado | RRF 0.0237 |  |

#### A3 — правила + NB-ранжирование — пользователь #24253

История: 12 товаров; следующий заказ: 28 товаров; попаданий: **3**. Latency: 2.4 мс.

| # | Товар | Скор | Попадание |
|---|---|---|---|
| 1 | Bag of Organic Bananas | скор 1.00 |  |
| 2 | Strawberries | скор 0.94 |  |
| 3 | Organic Strawberries | скор 0.93 | ✅ |
| 4 | Organic Blueberries | скор 0.92 |  |
| 5 | Organic Baby Spinach | скор 0.89 |  |
| 6 | Organic Avocado | скор 0.84 |  |
| 7 | Large Lemon | скор 0.84 | ✅ |
| 8 | Roma Tomato | скор 0.82 |  |
| 9 | Limes | скор 0.80 | ✅ |
| 10 | Red Onion | скор 0.77 |  |

#### Item-based CF — пользователь #24253

История: 12 товаров; следующий заказ: 28 товаров; попаданий: **2**. Latency: 8.2 мс.

| # | Товар | Скор | Попадание |
|---|---|---|---|
| 1 | Organic Hass Avocado | близость 1.230 |  |
| 2 | Organic Garlic | близость 1.147 |  |
| 3 | Organic Strawberries | близость 1.076 | ✅ |
| 4 | Organic Yellow Onion | близость 1.041 |  |
| 5 | Organic Baby Spinach | близость 1.016 |  |
| 6 | Organic Lemon | близость 0.960 |  |
| 7 | Organic Zucchini | близость 0.946 |  |
| 8 | Limes | близость 0.937 | ✅ |
| 9 | Organic Garnet Sweet Potato (Yam) | близость 0.927 |  |
| 10 | Fresh Cauliflower | близость 0.862 |  |

---

## 12. Где лежат артефакты

| Файл | Содержание |
|---|---|
| `docs/RESULTS.md` | этот файл: результаты, примеры и карта данных |
| `reports/report_<tag>.md` | авто-отчёт эксперимента (таблицы) |
| `reports/tables/benchmark_<tag>.csv` | единый бенчмарк всех моделей |
| `reports/tables/{val,test}_metrics_<tag>.csv` | метрики A1/A2/A3 и baseline |
| `reports/tables/explainers_<tag>.csv` | fidelity/глубина/стабильность |
| `reports/tables/cold_start_<tag>.csv` | cold-start |
| `reports/tables/k_selection_<tag>.csv` | подбор k |
| `reports/figures/*.png` | фигуры отчёта и скриншоты UI |
| `artifacts/rules_<tag>.parquet` | правила FP-Growth для A1/A2/A3 |
| `artifacts/kmeans_<tag>.joblib` | K-means |
| `artifacts/topn_<tag>.parquet` | top-N рекомендации всех моделей |
| `artifacts/ui_bundle_<tag>.joblib` | демо-бандл для интерфейса |

## 13. Как воспроизвести

```powershell
.venv\Scripts\python.exe run_experiments.py --smoke
.venv\Scripts\python.exe scripts\benchmark_all.py --tag smoke
.venv\Scripts\python.exe scripts\make_figures.py --tag smoke
.venv\Scripts\python.exe scripts\make_results_doc.py --tag smoke
.venv\Scripts\python.exe ui\server.py --tag smoke --port 8000 --open
```

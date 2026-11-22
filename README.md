# Instacart RecSys: мини-аналитическая рекомендательная система

Проект реализует и сравнивает рекомендательные алгоритмы на одном temporal
split датасета Instacart Market Basket Analysis. **Главные алгоритмы — из
курса прошлого семестра в «чистом виде»: FP-Growth и 1R**, реализованные с
нуля (своё FP-tree, майнинг частых наборов, правила и одноуровневый 1R).
Дополнительно — архитектуры из спецификации (A1/A2/A3) и baseline’ы
(popularity, Item-CF, User-CF, SVD) для сравнения.

В комплекте — веб-интерфейс для демонстрации: собираете корзину из 5 товаров,
выбираете алгоритм и видите рекомендации с обоснованием; отдельные вкладки
показывают сравнение метрик и готовые слайды. Отчёт РГР и презентация лежат
в `docs/`.

## Алгоритмы

**Алгоритмы курса в чистом виде (основные):**

| Алгоритм | Что делает | Формула |
|---|---|---|
| **FP-Growth** | своё FP-tree + майнинг частых наборов, правила X→Y, рекомендации по lift | `lift = supp(X∪Y)/(supp(X)·supp(Y))` |
| **1R** | выбирает один признак и одноуровневое правило «bin → раздел», рекомендует товары раздела | `f* = argmin_f error(f)` |
| **Гибрид RRF** | объединение FP-Growth и 1R | `Σ 1/(60 + rank)` |

Реализация — `src/classic/fpgrowth.py` и `src/classic/one_r.py`, без mlxtend
и без sklearn. Собственные правила FP-Growth совпадают по порядку величины с
эталонной библиотекой (≈208 тыс.), что подтверждает корректность.

**Архитектуры из спецификации (A1/A2/A3):** используют ассоциативные правила,
K-means и Naive Bayes; подробнее ниже.

**Дополнительные baseline (не из задания):** popularity, Item-CF, User-CF,
SVD — оставлены для сравнения с алгоритмами курса.

### Архитектуры из спецификации

| | A1 (control / fallback) | A2 (experimental / reference) | A3 (target) |
|---|---|---|---|
| Кандидаты | глобальные FP-Growth правила, отфильтрованные по поддержке в кластере | FP-Growth правила, жёстко отфильтрованные top-K категориями NB | FP-Growth правила по истории пользователя |
| K-means | фильтр правил по кластеру | контекст для NB-категории | контекст для NB-ранжирования |
| Финальный ранжировщик | lift/confidence правил | lift правил после категорийного фильтра | Naive Bayes |
| Объяснитель | ID3 | 1R (+ ID3 как ablation) | ID3 |
| Что объясняет | почему объект попал в top-N | почему NB выбрал категорию | почему NB поставил объект выше |

## Структура

```
run_experiments.py            единый запуск эксперимента и сборка отчёта
scripts/benchmark_all.py      единый бенчмарк: 1R/FP-Growth + A1/A2/A3 + baseline
scripts/build_demo_bundle.py  сборка демо-бандла для UI
scripts/make_figures.py       фигуры для отчёта
scripts/make_results_doc.py   генерация docs/RESULTS.md (результаты и примеры)
ui/server.py                  HTTP-сервер (stdlib) + JSON API
ui/static/                    index.html, styles.css, app.js
docs/RESULTS.md               результаты запусков и примеры работы
docs/REPORT_RGR.md            отчёт РГР
docs/PRESENTATION.md          тезисы презентации
src/config.py                 конфигурация (seed, N, пороги, пути)
src/data/loader.py            загрузка CSV с кэшем в parquet
src/data/split.py             единый temporal split: history / val / test
src/data/features.py          пользовательские и item-признаки (+ признаки корзины)
src/classic/fpgrowth.py       FP-Growth в чистом виде (FP-tree, правила)
src/classic/one_r.py          1R в чистом виде (одно правило по одному признаку)
src/classic/recommenders.py   доп. baseline: popularity, Item-CF, User-CF, SVD
src/models/rules.py           RuleSet и утилиты для A1/A2/A3
src/models/cluster.py         K-means
src/models/nb.py              ручной Naive Bayes (категории и объекты)
src/models/explain.py         суррогатные ID3 и 1R
src/arch/a1.py, a2.py, a3.py  пайплайны архитектур
src/demo/                     демо-бандл и онлайн-сервис для UI
src/baselines.py              baseline и ablation-ветки
src/evaluation/               метрики рекомендаций и дополнительные отчёты
artifacts/                    правила, K-means, top-N, бандл, кэш данных
reports/                      markdown-отчёт, CSV-таблицы, фигуры
```

## Данные

Скачайте Instacart Market Basket Analysis и положите CSV в `датасеты/`:

```
orders.csv
order_products__prior.csv
order_products__train.csv
products.csv
aisles.csv
departments.csv
sample_submission.csv
```

При первом запуске CSV кэшируются в `artifacts/cache/*.parquet`.

## Установка

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Запуск

Быстрый smoke-прогон (1200 пользователей, 3–5 кластеров, ~10–13 минут):

```powershell
.venv\Scripts\python.exe run_experiments.py --smoke
```

Полный эксперимент (параметры по умолчанию, ~20 000 пользователей):

```powershell
.venv\Scripts\python.exe run_experiments.py
```

Полезные флаги:

```powershell
.venv\Scripts\python.exe run_experiments.py --n-users 5000 --n 10 --tag medium
.venv\Scripts\python.exe run_experiments.py --no-ablations
```

Параметры также можно переопределять переменными окружения:
`RECSYS_N_USERS`, `RECSYS_N`, `RECSYS_SEED`, `RECSYS_MIN_SUPPORT`,
`RECSYS_MIN_CONFIDENCE`, `RECSYS_K_MAX`, `RECSYS_MAX_CANDIDATES`,
`RECSYS_EXPLAIN_ROWS`, `RECSYS_BOOTSTRAP`.

## Демо-интерфейс

Собирает бандл из артефактов эксперимента (один раз, ~15 с) и поднимает
веб-сервер на стандартной библиотеке Python — никаких npm/сборки:

```powershell
.venv\Scripts\python.exe ui\server.py --tag smoke --port 8000 --open
```

Открывается `http://127.0.0.1:8000/`. Что есть:

- **Демо** — корзина из 3–5 товаров (поиск, чипы, «5 популярных», «Случайные 5»),
  выбор одного из 10 алгоритмов (FP-Growth и 1R в чистом виде, A1/A2/A3,
  гибрид, baseline), N, «Рекомендовать» и «Сравнить все алгоритмы». Для
  реального пользователя показываются попадания в следующий заказ, который
  модель не видела; кнопка **«Найти пользователя с попаданием»** подбирает
  пользователя, на котором выбранный алгоритм угадал хотя бы один товар.
- Deep-links: `?mode=user&alg=a3&user=24253` (показательный пользователь),
  `?alg=item_cf&n=5` и т.п. — удобно для демонстрации.
- **Сравнение** — диаграммы Precision/Recall/MAP/HitRate/Coverage, таблица
  бенчмарка, подбор k, fidelity объяснителей, cold-start.

Вся справочная информация (описания алгоритмов, архитектуры, статистика,
результаты прогонов, примеры рекомендаций и карта данных «файл → что делает →
откуда читает») вынесена в текстовый файл **`docs/RESULTS.md`** (раздел 3)
и в Приложение Г отчёта РГР.

Сопутствующие команды:

```powershell
# единый бенчмарк: 1R/FP-Growth + A1/A2/A3 + baseline -> reports/tables/benchmark_<tag>.csv
.venv\Scripts\python.exe scripts\benchmark_all.py --tag smoke

# фигуры для отчёта -> reports/figures/*.png
.venv\Scripts\python.exe scripts\make_figures.py --tag smoke

# текстовый файл с результатами и примерами -> docs/RESULTS.md
.venv\Scripts\python.exe scripts\make_results_doc.py --tag smoke

# пересобрать демо-бандл (если меняли модели/данные)
.venv\Scripts\python.exe scripts\build_demo_bundle.py --tag smoke --force
```

Если артефактов `rules_<tag>.parquet` / `kmeans_<tag>.joblib` ещё нет, сначала
запустите `run_experiments.py --smoke`.

## Отчёт, презентация и результаты

- `docs/RESULTS.md` — **результаты запусков и примеры** (генерируется
  `scripts/make_results_doc.py`): конфигурация, исходный датасет, описания
  алгоритмов, **как и на каких данных обучаются модели**, метрики, примеры
  «корзина → топ-5» и «пользователь → попадания».
- `docs/REPORT_RGR.md` — отчёт РГР: постановка задачи, данные (включая §2.5
  «как обучаются модели»), все алгоритмы, реализация, эксперимент, результаты,
  выводы.
- `docs/PRESENTATION.md` — тезисы для защиты.
- `docs/presentation.pdf` — готовая LaTeX-презентация (beamer, 11 слайдов),
  исходник `docs/presentation.tex` и `Латех презентация/presentation.tex`.

Пересобрать презентацию после правок в `.tex`:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build_presentation.ps1
```

Скрипт компилирует `presentation.tex` в `Латех презентация` (два прохода
`pdflatex`), держит все служебные `.aux/.log/.nav/.toc` в
`Латех презентация/build` и кладёт готовый `presentation.pdf` рядом с
исходником. Перед защитой замените в `.tex` плейсхолдер `[ФИО, группа]`.

## Артефакты

- `reports/report_<tag>.md` — отчёт с таблицами, выводами и рекомендацией.
- `reports/tables/*_<tag>.csv` — метрики val/test, объяснители, latency,
  cold-start, sparsity, подбор k, единый бенчмарк.
- `reports/figures/*.png` — фигуры отчёта и скриншоты UI.
- `artifacts/rules_<tag>.parquet` — правила FP-Growth.
- `artifacts/kmeans_<tag>.joblib` — обученный K-means.
- `artifacts/topn_<tag>.parquet` — top-N рекомендации всех моделей.
- `artifacts/ui_bundle_<tag>.joblib` — демо-бандл для интерфейса.
- `artifacts/run_meta_<tag>.json` — конфигурация и время выполнения.

## Результаты smoke-прогона

1200 пользователей, 200 cold-start пользователей, N=10, seed=42, k=3.
Ключевые метрики на test-holdout:

| model | Тип | Precision@10 | MAP@10 | Coverage |
|---|---|---|---|---|
| User-CF | baseline | 0.02690 | 0.01243 | 0.00618 |
| Item-CF | baseline | 0.02208 | 0.01151 | 0.02045 |
| Popularity | baseline | 0.02108 | 0.01158 | 0.00091 |
| A3 | spec | 0.02089 | 0.01150 | 0.00539 |
| Гибрид FP-Growth + 1R | mix | 0.01242 | 0.00638 | 0.00576 |
| SVD | baseline | 0.01875 | 0.01033 | 0.01004 |
| A1 | spec | 0.01569 | 0.00626 | 0.00481 |
| **1R (pure)** | pure | 0.01492 | 0.00803 | 0.00149 |
| **FP-Growth (pure)** | pure | 0.01239 | 0.00465 | 0.00555 |
| A2 | spec | 0.01133 | 0.00484 | 0.00622 |

- **1R в чистом виде** (test P@10=0.0149) обходит простую правила-сортировку
  и A2: одно правило по одному признаку даёт осмысленные рекомендации.
- **FP-Growth в чистом виде** (test P@10=0.0124) воспроизводит глобальные
  правила lift один-в-один — это проверка корректности собственной реализации.
- A3 выигрывает у A1 по Precision/MAP на валидации и test (ΔPrecision≈+0.005).
- Гибрид FP-Growth + 1R даёт MAP 0.00638 на holdout — лучше FP-Growth (0.00465), но 1R остаётся лидером по MAP среди алгоритмов курса.
- Baseline’ы (User-CF, Item-CF, Popularity) — сильные ориентиры, но они
  дополнительные, не из задания.
- ID3 в A3: fidelity≈0.73, средняя глубина≈3.8, стабильность≈0.94.
- Cold-start (минимальная история): popularity-fallback Precision@10≈0.056.

Рекомендация: основная демонстрация — **FP-Growth и 1R в чистом виде**;
**A3** — целевая архитектура, **A1** — контроль/fallback, **A2** — reference.

## Особенности реализации

- **Единый split.** `history` — все prior-заказы, кроме последнего;
  `val` — последний prior-заказ; `test` — заказ из `eval_set=train`.
- **Cold-start.** В Instacart минимум 3 prior-заказа, поэтому «пустой»
  истории нет. Cold-сегмент — пользователи с минимальной историей, не
  попавшие в основную когорту; для них считается popularity-fallback.
- **A1 без взрыва правил.** Глобальные правила фильтруются по поддержке
  внутри кластера (`filter_rules_per_cluster`), а не пере-майнятся заново.
- **Воспроизводимость.** Один seed, одинаковые признаки, N и пороги для
  всех архитектур, baseline и ablation.

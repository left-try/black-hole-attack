# Воспроизводимость отчёта

Команды выполняются из корня репозитория. Ниже различаются пересборка текста отчёта, проверка сохранённых сводок и независимое повторение экспериментов. Последнее сейчас доступно только при наличии дополнительных локальных артефактов.

## Что доступно

- `results/` содержит небольшие сводки и таблицы, но не полные результаты каждого запуска. Например, основные значения NQ приведены в `results/nq-initial.md`, а результаты трёх разбиений — в `results/nq-replicated-validation.md` и `results/nq-replicated.csv`.
- `experiments/` содержит выбранные скрипты. Каталог `data/` исключён из Git; готовые выборки, векторы, индексы и полные ответы моделей не входят в репозиторий.
- Каталог `report/` содержит PDF, исходник `build_report.py`, `chart_data.json` и сводки дополнительных опытов. Эти файлы позволяют пересобрать PDF. Исходник включает текст и часть чисел непосредственно в код; графики используют `chart_data.json`. Пересборка PDF не пересчитывает эксперименты и не проверяет совпадение с их сырыми результатами.
- Версии зависимостей экспериментов и ревизии модели и датасетов не зафиксированы. Даже при наличии входных файлов идентичность результатов на другом окружении не гарантирована.

## Пересборка локального отчёта

Нужны Python, `uv`, `report/build_report.py`, `report/chart_data.json` и пара шрифтов Arial или DejaVu Sans, которую находит скрипт. Сохраните копию существующего PDF: сборка перезаписывает `report/Black-Hole-Attack-Report.pdf`.

```bash
uv venv
uv pip install -r report/requirements.txt
uv run --no-project python report/build_report.py
```

Проверьте полученный PDF визуально и сопоставьте значения и подписи графиков со сводками в `results/` и локальными `report/evidence/`. Визуальное и численное совпадение с прежней сборкой автоматически не проверяется.

## Подготовка опытов

Для поисковых опытов установите зависимости и загрузите исходные данные:

```bash
uv venv
uv pip install -r requirements-experiments.txt
uv run --no-project python scripts/download_datasets.py
```

Загрузка требует сети и создаёт только исходные Parquet-файлы NQ и FiQA в `data/datasets/`. Она не создаёт перечисленные ниже подвыборки и векторы. Не подменяйте отсутствующие файлы произвольными данными: это будет другой эксперимент.

### Новое независимое повторение NQ

Если исходные выборки утрачены, можно построить **новые**, а не восстановить прежние значения из отчёта. Скрипт выбирает 250 000 документов жертвы и 20 000 непересекающихся кандидатов с seed 42; известные документы из qrels исключаются из кандидатов. Он отказывается перезаписывать существующие каталоги и записывает `data/experiment/nq_reproduction_manifest.json` с хешами исходных файлов и версиями Python, NumPy и pandas. Зафиксируйте также версии остальных пакетов перед запуском. Понадобятся загрузка модели Contriever, много места и вычислительных ресурсов; GPU существенно ускоряет кодирование.

```bash
uv run --no-project python experiments/prepare_nq_reproduction.py
uv pip freeze > data/experiment/nq_reproduction_requirements.txt
uv run --no-project python src/process_data/encode.py --model contriever --dataset nq --dataset-dir data/experiment/nq_250000_nested_seed42/datasets --output-dir data/experiment/nq_250000_nested_seed42/vector
uv run --no-project python src/process_data/encode.py --model contriever --dataset nq --dataset-dir data/experiment/nq_250000_nested_seed42/datasets --output-dir data/experiment/nq_250000_nested_seed42/vector --queries
uv run --no-project python src/process_data/encode.py --model contriever --dataset nq --dataset-dir data/experiment/nq_surrogate_large_candidates/datasets --output-dir data/experiment/nq_surrogate_large_candidates/vector
uv run --no-project python experiments/run_nq_query_centroid_replicated_validation.py
uv run --no-project python experiments/run_nq_query_centroid_ann_validation.py
```

Сохраните манифест, список пакетов, полученные `results.json` и `summary.csv`, а также точную ревизию загруженной модели. Кодировщик без параметра `--revision` загружает текущую ревизию модели, а загрузчик — текущие ревизии датасетов; хеши входных Parquet позволяют обнаружить изменение данных, но не фиксируют ревизию модели. Для повторения прежних чисел потребуются именно прежние артефакты и окружение. Новые результаты нужно обозначать отдельно и сравнивать с ними только с учётом этих различий.

Для повторной серии NQ необходимы следующие согласованные по порядку строк файлы:

```text
data/experiment/
├── nq_250000_nested_seed42/
│   ├── datasets/nq/corpus.parquet
│   ├── datasets/nq/qrels.parquet
│   └── vector/
│       ├── contriever_nq.npy
│       ├── contriever_nq_texts.parquet
│       ├── contriever_nq_queries.npy
│       └── contriever_nq_queries_texts.parquet
└── nq_surrogate_large_candidates/
    ├── datasets/nq/corpus.parquet
    └── vector/
        ├── contriever_nq.npy
        └── contriever_nq_texts.parquet
```

При наличии этих файлов выполните команды по порядку: ANN использует `results.json`, созданный предыдущим запуском. Результаты сохраняются в соответствующих подкаталогах `data/experiment/` и могут перезаписать результаты прошлых запусков.

```bash
uv run --no-project python experiments/run_nq_query_centroid_replicated_validation.py
uv run --no-project python experiments/run_nq_query_centroid_ann_validation.py
```

Сопоставьте `summary.csv` и `results.json` каждого запуска со сводками `results/nq-replicated-validation.md` и `results/nq-ann-validation.md`. В повторной серии используются три seed разбиения и три seed случайного контроля; они заданы в скрипте. Выводы сводки основаны на средних по разбиениям, а не на одном запуске.

Исходный результат NQ с пулом 100 000 кандидатов требует отдельный каталог `nq_query_centroid_candidates_100k` с корпусом и векторами в той же структуре. Для него нужны также данные жертвы выше. Команда явно задаёт имена, отличающиеся от значений по умолчанию:

```bash
uv run --no-project python experiments/run_nq_query_centroid_document_attack.py --candidate-experiment nq_query_centroid_candidates_100k --output-experiment nq_query_centroid_document_attack_100k
```

`prepare_nq_query_centroid_candidates.py` формирует этот пул только при наличии выборки жертвы и двух предыдущих пулов кандидатов; векторы он не создаёт. Скрипт подготовки точной выборки жертвы и полного набора исходных пулов в опубликованных материалах не установлен. Поэтому по одной только загрузке BEIR восстановить исходные выборки и доказать точное совпадение нельзя.

Для FiQA и защит дополнительно нужны векторы FiQA в `data/experiment/fiqa_cross_dataset_validation/vector/` и другие входы, указанные в соответствующих скриптах. Проверка защиты использует результаты исходного опыта NQ и синтетический пакет `fiqa_compromised_vector_dataset_import/poisoned_import_58/`; она также ожидает модель Contriever в локальном кэше. Генеративные опыты требуют доступ к указанной в скрипте модели и её входам; в опубликованном наборе нет всех исходных ответов для независимого пересчёта.

Для полноценного повторения необходимо сохранить и предоставить точные ID и порядок выборок, настройки и ревизии датасетов и модели, способ кодирования, версии окружения и полные результаты либо инструкции их детерминированного получения. До этого сводки остаются проверяемыми на внутреннюю согласованность, но не полностью воспроизводимыми с нуля.

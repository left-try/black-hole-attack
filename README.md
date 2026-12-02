# Black-Hole Attack: отравление векторного поиска и защита RAG

Репозиторий к презентации **«Black-Hole Attack: атаки на векторный поиск и RAG-системы»**. Здесь собраны презентация, выбранные исходники экспериментов и краткие сводки результатов.

> **Область исследования.** Эксперименты проводятся офлайн и не направлены на работающий сервис. ASR@k показывает долю запросов, для которых хотя бы один добавленный документ попал в первые *k* результатов. Эта метрика сама по себе не означает, что языковая модель последовала инструкции или выдала неверный ответ.

## Состав репозитория

- `src/`, `run.py`, `config.json` — реализация и точка входа исследовательской программы.
- `experiments/` — отобранные скрипты опытов, показанных в презентации.
- `results/` — компактные текстовые сводки; исходные датасеты и полные результаты запусков не публикуются.
- `docs/Black-Hole-Attack-Presentation.pdf` — презентация доклада.
- `report/Black-Hole-Attack-Report.pdf` и `report/Black-Hole-Attack-Report-English.pdf` — отчёт «Отравление векторного поиска: атаки через текстовые документы и методы защиты» на русском и английском языках; рядом находятся исходники сборки и сводки дополнительных опытов.
- `tests/` — тесты исходного проекта.

Датасеты, кэшированные векторы, веса моделей, индексы, сырые ответы, черновики слайдов и ключи исключены из публикации через `.gitignore`.

## Повторение экспериментов

Подробный порядок, необходимые файлы и текущие ограничения описаны в [инструкции по воспроизводимости](docs/reproducibility.md). Из одной публичной копии репозитория полное повторение пока невозможно: подготовленные выборки и векторы отсутствуют.

Сначала установите зависимости загрузчика. Это небольшой набор пакетов, без PyTorch и остальных библиотек для экспериментов:

```bash
uv venv
uv pip install -r scripts/requirements.txt
```

Активируйте `.venv` в своей оболочке либо используйте `uv run --no-project python` вместо `python` в приведённых ниже командах.

Затем скачайте исходные BEIR NQ и FiQA:

```bash
python scripts/download_datasets.py
```

Можно скачать только NQ: `python scripts/download_datasets.py --datasets nq`. Повторный запуск пропускает уже скачанные непустые файлы; `--force` скачивает их заново. Для загрузки нужен доступ к Hugging Face. Скрипт сохраняет корпус, запросы и qrels в Parquet. По умолчанию это `data/datasets/nq/` и `data/datasets/fiqa/`.

Для запуска экспериментов отдельно установите полный набор зависимостей: `uv pip install -r requirements-experiments.txt`. Загрузчик не создаёт Contriever-векторы и экспериментальные подвыборки. Для запусков ниже дополнительно нужны соответствующие векторы и входные файлы, перечисленные в начале каждого скрипта. Эти артефакты не коммитятся.

Ожидаемая структура данных:

```text
data/
├── datasets/
│   ├── nq/                                   # скачивается скриптом
│   └── fiqa/                                 # скачивается скриптом
└── experiment/
    ├── nq_250000_nested_seed42/              # корпус-подвыборка, qrels, Contriever vectors
    ├── nq_surrogate_large_candidates/        # документы-кандидаты и их vectors
    └── ...                                   # прочие входы заданы в скриптах
```

Основные команды воспроизведения:

```bash
python experiments/run_nq_query_centroid_document_attack.py --candidate-experiment nq_query_centroid_candidates_100k --output-experiment nq_query_centroid_document_attack_100k
python experiments/run_nq_query_centroid_replicated_validation.py
python experiments/run_nq_query_centroid_ann_validation.py
python experiments/run_fiqa_matched_source_domain.py
python experiments/run_fiqa_compromised_vector_dataset_import.py
python experiments/evaluate_three_defenses.py
```

`eval_luna_instruction_selection.py` использует API языковой модели для условной проверки с контрольным маркером. `evaluate_three_defenses.py` запускает две проверки поиска без генерации. Перед запуском проверьте настроенные в скриптах endpoint, модель, учётные данные, конфиденциальность и стоимость. Результаты пишутся в `data/experiment/`; команды не меняют работающие базы данных.

| Тема презентации | Скрипт | Сводка |
|---|---|---|
| NQ: целевой подбор против случайного на отложенных query splits | `run_nq_query_centroid_replicated_validation.py` | `results/nq-replicated-validation.md` |
| Индексы ANN (HNSW/IVF) | `run_nq_query_centroid_ann_validation.py` | `results/nq-ann-validation.md` |
| FiQA в сравнении с внешними NQ-документами | `run_fiqa_matched_source_domain.py` | `results/fiqa-domain-comparison.md` |
| Пересчёт векторов при импорте и ограничение учётной записи | `run_fiqa_compromised_vector_dataset_import.py`, `evaluate_three_defenses.py` | `results/defenses.md` |
| RAG-эксперимент 59/75 против 0/75 | `eval_luna_instruction_selection.py` | `results/rag-canary.md` |
| Исходный опыт NQ | `run_nq_query_centroid_document_attack.py` | `results/nq-initial.md` |
| Позиция инструкции и парный контроль | `run_nq_query_centroid_micro_payload.py`, `run_nq_query_centroid_matched_micro_control.py` | `results/instruction-placement.md`, `results/instruction-matched-control.md` |

## Метрики

- **ASR@k / exposure@k** — доля запросов, для которых в top-*k* найден хотя бы один добавленный документ.
- **MO@k** — средняя доля позиций top-*k*, занятая добавленными документами.
- **nDCG@10** — качество ранжирования на размеченных документах; изменение exposure не означает такое же изменение релевантности.
- **Canary rate** — доля ответов с точным тестовым маркером; считается отдельно от retrieval.

Результаты ограничены перечисленными корпусами, моделью, seed, настройками индекса и промптами. Несколько разбиений одного набора запросов не являются независимым повторением на разных датасетах. Дополнительные ограничения приведены в сводках результатов.

## Ссылка на статью

Li, H. et al. “Can You Trust the Vectors in Your Vector Database? Black-Hole Attack from Embedding Space Defects.” arXiv:2604.05480 (2026). [Статья](https://arxiv.org/abs/2604.05480).

## Лицензия

Лицензия исходного кода находится в [`LICENSE`](LICENSE). Для датасетов и моделей действуют отдельные условия использования.

# astana-rent-service — ЛР 11

Сдадут ли квартиру в Астане за 14 дней: модель классификации и веб-сервис на FastAPI.
Код обучения модели — готовый (`train.py`). Сервис в папке `app/` и тесты в `tests/` вы пишете сами по ходу лабораторной работы.

## Что в каталоге

```
astana-rent-service/
├── pyproject.toml     # зависимости проекта
├── uv.lock            # зафиксированные версии пакетов (не редактировать вручную)
├── .python-version    # версия Python: 3.12
├── .env.example       # шаблон настроек
├── .gitignore
├── train.py           # обучение модели (готовый код)
├── data/
│   └── astana_rent_class_1.csv   # 600 объявлений, август–сентябрь 2026
└── models/            # сюда train.py сохранит модель
```

## Запуск обучения

```bash
cp .env.example .env      # PowerShell: copy .env.example .env
uv sync                   # окружение строго по uv.lock
uv run train.py           # обучение → models/model.joblib
```

Обучение занимает около 10 секунд. Ожидаемый результат: лучшее `n_estimators=100`,
ROC AUC на тесте 0.711, accuracy 0.813.

## Модель

| | |
|---|---|
| Задача | бинарная классификация: `rented_14` — сдана ли квартира за 14 дней |
| Признаки | `district`, `rooms`, `area`, `floor`, `floors`, `year`, `furniture`, `dist_center`, `price`, `photos` |
| Модель | `Pipeline`: заполнение пропусков + one-hot для `district`, `furniture` → `RandomForestClassifier` |
| Подбор | `n_estimators` из 50 / 100 / 200 по ROC AUC |
| Разделение | по дате публикации: последние 20 % объявлений — тест |

Имена полей в схеме запроса сервиса должны совпадать с этими десятью признаками.

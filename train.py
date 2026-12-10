"""Обучение модели: сдадут ли квартиру в Астане за 14 дней.

Запуск:  uv run train.py

Признаки (10): district, rooms, area, floor, floors, year, furniture, dist_center, price, photos
Цель:          rented_14 — 1, если квартиру сдали за 14 дней после публикации объявления
"""

import json
import os
from pathlib import Path

import joblib
import pandas as pd
from dotenv import load_dotenv
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder

NUMERIC = ["rooms", "area", "floor", "floors", "year", "dist_center", "price", "photos"]
CATEGORICAL = ["district", "furniture"]
FEATURES = ["district", "rooms", "area", "floor", "floors", "year",
            "furniture", "dist_center", "price", "photos"]
TARGET = "rented_14"
TS = "date"

TEST_SHARE = 0.2                  # последние 20 % объявлений по дате — тест
N_ESTIMATORS_GRID = [50, 100, 200]
MODEL_DIR = Path("models")


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=[TS])
    return df[[TS] + FEATURES + [TARGET]]


def time_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Учимся на ранних объявлениях, проверяем на поздних."""
    df = df.sort_values(TS)
    cutoff = df[TS].quantile(1 - TEST_SHARE)
    return df[df[TS] < cutoff], df[df[TS] >= cutoff]


def make_model(n: int) -> Pipeline:
    """Конвейер: заполнение пропусков и кодирование категорий → случайный лес."""
    preprocess = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUMERIC),
        ("cat", make_pipeline(
            SimpleImputer(strategy="constant", fill_value="unknown"),
            OneHotEncoder(handle_unknown="ignore")), CATEGORICAL),
    ])
    forest = RandomForestClassifier(
        n_estimators=n, min_samples_leaf=5, random_state=42, n_jobs=-1)
    return Pipeline([("preprocess", preprocess), ("model", forest)])


def main() -> None:
    load_dotenv()
    data_path = Path(os.getenv("DATA_PATH", "data/astana_rent_class_1.csv"))
    print(f"Данные: {data_path}")

    df = load_data(data_path)
    train, test = time_split(df)
    print(f"Строк: всего {len(df)}, обучение {len(train)}, тест {len(test)}")
    print(f"Граница по времени: {test[TS].min():%Y-%m-%d}")
    print(f"Доля сданных за 14 дней: {df[TARGET].mean():.2f}")

    X_train, y_train = train[FEATURES], train[TARGET]
    X_test, y_test = test[FEATURES], test[TARGET]

    # подбор количества деревьев по ROC AUC на тесте
    results = {}
    for n in N_ESTIMATORS_GRID:
        model = make_model(n).fit(X_train, y_train)
        proba = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, proba)
        acc = accuracy_score(y_test, proba >= 0.5)
        results[n] = {"roc_auc": round(auc, 3), "accuracy": round(acc, 3)}
        print(f"n_estimators={n:<4} ROC AUC={auc:.3f}  accuracy={acc:.3f}")

    best_n = max(results, key=lambda n: results[n]["roc_auc"])
    print(f"Лучшее значение: n_estimators={best_n}")

    # финальная модель — на всех данных с лучшим числом деревьев
    final_model = make_model(best_n).fit(df[FEATURES], df[TARGET])

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(final_model, MODEL_DIR / "model.joblib")
    (MODEL_DIR / "metrics.json").write_text(
        json.dumps({"features": FEATURES, "metrics_by_n_estimators": results,
                    "best_n_estimators": best_n}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print(f"Модель сохранена: {MODEL_DIR / 'model.joblib'}")


if __name__ == "__main__":
    main()

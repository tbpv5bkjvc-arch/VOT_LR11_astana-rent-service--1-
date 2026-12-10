"""Готовая обёртка над обученной моделью. Изменять не нужно."""

import joblib
import numpy as np
import pandas as pd


class RentalPredictor:
    """Загружает модель из файла и оценивает вероятность сдачи квартиры за 14 дней."""

    def __init__(self, path: str):
        self.model = joblib.load(path)

    @property
    def features(self) -> list[str]:
        """Признаки, на которых обучалась модель, в порядке обучения."""
        return list(self.model.feature_names_in_)

    def predict(self, data: dict) -> float:
        """Принимает словарь признаков, возвращает вероятность сдачи за 14 дней."""
        X = pd.DataFrame([data], columns=self.features)
        X = X.where(X.notna(), np.nan)
        return float(self.model.predict_proba(X)[0, 1])

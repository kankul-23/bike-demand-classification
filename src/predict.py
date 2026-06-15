"""
Классификация спроса на велосипеды.

Скрипт для получения предсказаний
с использованием обученной модели.
"""

from pathlib import Path

import joblib
import pandas as pd


# ==================================================
# Пути проекта
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "best_xgb_model.pkl"
)


# ==================================================
# Загрузка модели
# ==================================================

def load_model():
    """
    Загрузка обученной модели.
    """

    return joblib.load(MODEL_PATH)


# ==================================================
# Предсказание класса спроса
# ==================================================

def predict_demand(model, sample):

    prediction = model.predict(sample)

    demand_labels = {
        0: "Низкий спрос",
        1: "Средний спрос",
        2: "Высокий спрос"
    }

    predicted_class = int(prediction[0])

    print("\nРезультат прогнозирования:")
    print(
        f"Класс спроса: {predicted_class}"
    )

    print(
        f"Интерпретация: "
        f"{demand_labels[predicted_class]}"
    )

    return predicted_class


# ==================================================
# Пример использования
# ==================================================

def main():

    print("\nЗагрузка модели...")

    model = load_model()

    print("Модель успешно загружена.")

    # Пример наблюдения

    sample = pd.DataFrame([{

        "Hour": 18,

        "Temperature(°C)": 24,

        "Humidity(%)": 45,

        "Wind speed (m/s)": 2.0,

        "Visibility (10m)": 2000,

        "Solar Radiation (MJ/m2)": 1.2,

        "Rainfall(mm)": 0,

        "Snowfall (cm)": 0,

        "Holiday": 0,

        "Month": 7,

        "Day_Friday": 0,
        "Day_Monday": 0,
        "Day_Saturday": 0,
        "Day_Sunday": 0,
        "Day_Thursday": 0,
        "Day_Tuesday": 1,
        "Day_Wednesday": 0

    }])

    predict_demand(
        model,
        sample
    )


if __name__ == "__main__":
    main()
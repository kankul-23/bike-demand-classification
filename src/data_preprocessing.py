"""
Классификация спроса на велосипеды.

Подготовка данных для обучения моделей.

Основные этапы:
1. Очистка данных
2. Feature Engineering
3. Создание целевой переменной
4. Кодирование категориальных признаков
5. Отбор признаков
6. Сохранение подготовленного датасета
"""

from pathlib import Path

import pandas as pd


# ==================================================
# Пути проекта
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "SeoulBikeData.csv"
)

PROCESSED_DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed_bike_data.csv"
)


# ==================================================
# Загрузка данных
# ==================================================

def load_data():
    """Загрузка исходного датасета."""

    return pd.read_csv(
        RAW_DATA_PATH,
        encoding="unicode_escape"
    )


# ==================================================
# Очистка данных
# ==================================================

def remove_non_functioning_days(df):
    """
    Удаление дней,
    когда сервис проката не работал.
    """

    return df[
        df["Functioning Day"] == "Yes"
    ].copy()


# ==================================================
# Создание признаков
# ==================================================

def create_datetime_features(df):
    """
    Создание календарных признаков.
    """

    df = df.copy()

    df["Datetime"] = pd.to_datetime(
        df["Date"],
        format="%d/%m/%Y"
    )

    df["Month"] = df["Datetime"].dt.month

    df["Day_of_week"] = (
        df["Datetime"]
        .dt.day_name()
    )

    return df


def encode_holiday(df):
    """
    Кодирование праздников.
    """

    df = df.copy()

    df["Holiday"] = df["Holiday"].map(
        {
            "Holiday": 1,
            "No Holiday": 0
        }
    )

    return df


# ==================================================
# Создание целевой переменной
# ==================================================

def create_demand_class(df):
    """
    Разделение спроса на 3 класса
    по тертилям.
    """

    df = df.copy()

    q33 = (
        df["Rented Bike Count"]
        .quantile(0.33)
    )

    q66 = (
        df["Rented Bike Count"]
        .quantile(0.66)
    )

    bins = [
        -1,
        q33,
        q66,
        df["Rented Bike Count"].max()
    ]

    labels = [0, 1, 2]

    df["Demand_Class"] = pd.cut(
        df["Rented Bike Count"],
        bins=bins,
        labels=labels
    ).astype(int)

    return df


def encode_weekday(df):
    """
    One-Hot Encoding дня недели.
    """

    return pd.get_dummies(
        df,
        columns=["Day_of_week"],
        prefix="Day",
        dtype=int
    )


# ==================================================
# Отбор признаков
# ==================================================

def drop_unused_features(df):
    """
    Удаление признаков,
    не участвующих в моделировании.
    """

    columns_to_drop = [

        "Functioning Day",
        "Datetime",
        "Dew point temperature(°C)",
        "Seasons"

    ]

    return df.drop(
        columns=columns_to_drop
    )


# ==================================================
# Сохранение данных
# ==================================================

def save_data(df):
    """
    Сохранение подготовленного датасета.
    """

    df.to_csv(
        PROCESSED_DATA_PATH,
        index=False
    )

    print(
        f"\nФайл сохранён:\n{PROCESSED_DATA_PATH}"
    )


# ==================================================
# Основной пайплайн
# ==================================================

def main():

    print("\nЗагрузка данных...")

    df = load_data()

    print(
        f"Исходный размер: {df.shape}"
    )

    # Очистка
    df = remove_non_functioning_days(df)

    # Feature Engineering
    df = create_datetime_features(df)

    df = encode_holiday(df)

    df = create_demand_class(df)

    df = encode_weekday(df)

    # Feature Selection
    df = drop_unused_features(df)

    print(
        f"Размер после обработки: {df.shape}"
    )

    print("\nРаспределение классов:")

    print(
        df["Demand_Class"]
        .value_counts(normalize=True)
        .sort_index()
    )

    print("\nИтоговые признаки:")

    for column in df.columns:
        print(column)

    save_data(df)


if __name__ == "__main__":
    main()


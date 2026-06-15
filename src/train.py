"""
Классификация спроса на велосипеды

Пайплайн обучения и сравнения моделей машинного обучения.

Модели:
1. Random Forest
2. XGBoost

Лучшая модель автоматически сохраняется в папку models.
"""

import joblib
import pandas as pd

from sklearn.model_selection import (
    train_test_split
)

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

from xgboost import XGBClassifier


# ==================================================
# Пути проекта
# ==================================================

DATA_PATH = "../data/processed_bike_data.csv"

MODEL_PATH = "../models/best_xgb_model.pkl"


# ==================================================
# Загрузка данных
# ==================================================

def load_data():

    df = pd.read_csv(DATA_PATH)

    return df


# ==================================================
# Подготовка выборки
# ==================================================

def prepare_data(df):

    X = df.drop(
        columns=[
            "Demand_Class",
            "Rented Bike Count",
            "Date"
        ]
    )

    y = df["Demand_Class"]

    X_train, X_test, y_train, y_test = (
        train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y
        )
    )

    return (
        X_train,
        X_test,
        y_train,
        y_test
    )


# ==================================================
# RANDOM FOREST
# ==================================================

def train_random_forest(
    X_train,
    y_train
):

    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )

    rf.fit(
        X_train,
        y_train
    )

    return rf


# ==================================================
# XGBOOST
# ==================================================

def train_xgboost(
    X_train,
    y_train
):
    xgb = XGBClassifier(
        n_estimators=474,
        max_depth=7,
        learning_rate=0.114,
        subsample=0.954,
        colsample_bytree=0.979,
        min_child_weight=1,
        random_state=23,
        eval_metric="mlogloss"
    )

    xgb.fit(
        X_train,
        y_train
    )

    return xgb



# ==================================================
# Оценка качества модели
# ==================================================

def evaluate_model(
    model,
    X_test,
    y_test
):

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    f1 = f1_score(
        y_test,
        y_pred,
        average="macro"
    )

    print(
        classification_report(
            y_test,
            y_pred
        )
    )

    return accuracy, f1


# ==================================================
# Сохранение модели
# ==================================================

def save_model(model):

    joblib.dump(
        model,
        MODEL_PATH
    )

    print(
        f"\nModel saved:\n{MODEL_PATH}"
    )


# ==================================================
# Основной пайплайн
# ==================================================

def main():

    print(
        "\nLoading data..."
    )

    df = load_data()

    (
        X_train,
        X_test,
        y_train,
        y_test
    ) = prepare_data(df)

    print(
        f"\nTrain shape: {X_train.shape}"
    )

    print(
        f"Test shape: {X_test.shape}"
    )

    # ======================================

    print(
        "\nTraining Random Forest..."
    )

    rf = train_random_forest(
        X_train,
        y_train
    )

    rf_acc, rf_f1 = evaluate_model(
        rf,
        X_test,
        y_test
    )

    # ======================================

    print(
        "\nTraining XGBoost..."
    )

    xgb = train_xgboost(
        X_train,
        y_train
    )

    xgb_acc, xgb_f1 = evaluate_model(
        xgb,
        X_test,
        y_test
    )

    # ======================================

    comparison = pd.DataFrame({

        "Model": [
            "Random Forest",
            "XGBoost"
        ],

        "Accuracy": [
            rf_acc,
            xgb_acc
        ],

        "F1 Macro": [
            rf_f1,
            xgb_f1
        ]
    })

    print(
        "\nModel comparison:"
    )

    print(
        comparison.sort_values(
            by="F1 Macro",
            ascending=False
        )
    )

    save_model(
        xgb
    )

if __name__ == "__main__":
    main()
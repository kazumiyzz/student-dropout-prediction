"""Skrip pelatihan ulang kedua model (Feedforward Neural Network & Random Forest)."""

import json
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from utils.config import (
    FEATURE_COLS,
    METRICS_PATH,
    MLP_MODEL_PATH,
    MODELS_DIR,
    RAW_DATA_PATH,
    RF_MODEL_PATH,
    TARGET_COL,
)
from utils.evaluation import compute_metrics
from utils.preprocessing import (
    augment_training_data,
    build_preprocessor,
    load_raw_dataset,
)


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_raw_dataset(RAW_DATA_PATH)

    X = df[FEATURE_COLS].copy()
    y = df[TARGET_COL].astype(int).copy()

    X_train_raw, X_test, y_train_raw, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train_aug, y_train_aug = augment_training_data(
        X_train_raw, y_train_raw, target_total_train=18000, random_state=42
    )

    mlp_pipeline = Pipeline(
        [
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                MLPClassifier(
                    hidden_layer_sizes=(64, 32),
                    activation="relu",
                    solver="adam",
                    alpha=0.01,
                    batch_size=64,
                    learning_rate_init=0.001,
                    max_iter=100,
                    early_stopping=True,
                    validation_fraction=0.15,
                    n_iter_no_change=12,
                    random_state=42,
                ),
            ),
        ]
    )

    rf_pipeline = Pipeline(
        [
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=150,
                    max_depth=10,
                    min_samples_split=6,
                    min_samples_leaf=3,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    print("Melatih Model 1: Feedforward Neural Network (MLP)...")
    mlp_pipeline.fit(X_train_aug, y_train_aug)
    joblib.dump(mlp_pipeline, MLP_MODEL_PATH, compress=3)

    print("Melatih Model 2: Random Forest...")
    rf_pipeline.fit(X_train_aug, y_train_aug)
    joblib.dump(rf_pipeline, RF_MODEL_PATH, compress=3)

    metrics = [
        compute_metrics(
            "Feedforward Neural Network (MLP)",
            y_test,
            mlp_pipeline.predict(X_test),
            mlp_pipeline.predict_proba(X_test)[:, 1],
        ),
        compute_metrics(
            "Random Forest",
            y_test,
            rf_pipeline.predict(X_test),
            rf_pipeline.predict_proba(X_test)[:, 1],
        ),
    ]

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("Selesai! Hasil evaluasi:")
    for row in metrics:
        print(row)


if __name__ == "__main__":
    main()

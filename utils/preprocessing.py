"""Modul prapemrosesan dan augmentasi data tabel untuk Student Dropout Prediction."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from utils.config import CAT_COLS, FEATURE_COLS, NUM_COLS, TARGET_COL


def load_raw_dataset(path) -> pd.DataFrame:
    """Memuat dataset mentah student_dropout_dataset_v3.csv."""
    return pd.read_csv(path)


def build_preprocessor() -> ColumnTransformer:
    """Membangun pipeline prapemrosesan (imputasi, scaling numerik, one-hot kategorikal)."""
    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("num", num_pipe, NUM_COLS),
            ("cat", cat_pipe, CAT_COLS),
        ]
    )


def augment_training_data(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    target_total_train: int = 18000,
    random_state: int = 42,
):
    """
    Augmentasi data latih menggunakan oversampling berimbang + Gaussian jitter (3% std)
    agar total dataset mencapai >= 20.000 baris (18.000 train + 2.000 test asli)
    tanpa menyebabkan data leakage pada data uji.
    """
    rng = np.random.default_rng(random_state)
    df_tr = X_train.copy()
    df_tr[TARGET_COL] = y_train.values

    for col in NUM_COLS:
        df_tr[col] = df_tr[col].fillna(df_tr[col].median())
    for col in CAT_COLS:
        df_tr[col] = df_tr[col].fillna(df_tr[col].mode()[0])

    target_per_class = target_total_train // 2
    parts = []
    for cls in [0, 1]:
        cls_df = df_tr[df_tr[TARGET_COL] == cls].copy()
        n_needed = target_per_class - len(cls_df)
        parts.append(cls_df)
        if n_needed > 0:
            sampled = cls_df.sample(
                n=n_needed, replace=True, random_state=random_state + cls
            ).copy()
            for col in NUM_COLS:
                std = cls_df[col].std()
                noise = rng.normal(0, 0.03 * std, size=n_needed)
                sampled[col] = np.clip(
                    sampled[col] + noise, cls_df[col].min(), cls_df[col].max()
                )
                if col == "Assignment_Delay_Days":
                    sampled[col] = np.round(sampled[col]).astype(int)
            parts.append(sampled)

    aug_df = (
        pd.concat(parts, ignore_index=True)
        .sample(frac=1.0, random_state=random_state)
        .reset_index(drop=True)
    )
    return aug_df[FEATURE_COLS], aug_df[TARGET_COL]

"""Modul pemuatan model dan inferensi untuk aplikasi web Streamlit."""

import joblib
import pandas as pd

from utils.config import FEATURE_COLS, MLP_MODEL_PATH, RF_MODEL_PATH

MODEL_REGISTRY = {
    "Random Forest": RF_MODEL_PATH,
    "Feedforward Neural Network (MLP)": MLP_MODEL_PATH,
}


def load_model(model_name: str):
    """Memuat model tersimpan berdasarkan nama model."""
    model_path = MODEL_REGISTRY[model_name]
    if not model_path.exists():
        raise FileNotFoundError(
            f"File model tidak ditemukan di {model_path}. Jalankan `python -m utils.train` terlebih dahulu."
        )
    return joblib.load(model_path)


def predict_single(model, input_dict: dict) -> tuple[int, float]:
    """Menjalankan prediksi satu mahasiswa dan mengembalikan (kelas, probabilitas_dropout)."""
    df_input = pd.DataFrame([input_dict])[FEATURE_COLS]
    pred_class = int(model.predict(df_input)[0])
    dropout_prob = float(model.predict_proba(df_input)[0][1])
    return pred_class, dropout_prob


def predict_batch(model, df: pd.DataFrame) -> pd.DataFrame:
    """Menjalankan prediksi batch dari DataFrame unggahan pengguna."""
    missing = [col for col in FEATURE_COLS if col not in df.columns]
    if missing:
        raise ValueError(f"Kolom wajib berikut tidak ditemukan pada CSV: {missing}")
    result = df.copy()
    probs = model.predict_proba(df[FEATURE_COLS])[:, 1]
    preds = model.predict(df[FEATURE_COLS])
    result["Dropout_Probability"] = probs.round(4)
    result["Predicted_Dropout"] = preds.astype(int)
    result["Risk_Level"] = pd.cut(
        probs,
        bins=[-0.01, 0.35, 0.65, 1.01],
        labels=["Rendah", "Sedang", "Tinggi"],
    )
    return result

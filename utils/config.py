"""Konfigurasi fitur dan path relatif (aman untuk path berspasi di Windows)."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = BASE_DIR / "assets" / "dataset" / "student_dropout_dataset_v3.csv"
SAMPLE_BATCH_PATH = BASE_DIR / "assets" / "dataset" / "sample_batch_input.csv"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

MLP_MODEL_PATH = MODELS_DIR / "model_fnn_mlp.joblib"
RF_MODEL_PATH = MODELS_DIR / "model_random_forest.joblib"
METRICS_PATH = MODELS_DIR / "metrics_comparison.json"

NUM_COLS = [
    "Age",
    "Family_Income",
    "Study_Hours_per_Day",
    "Attendance_Rate",
    "Assignment_Delay_Days",
    "Travel_Time_Minutes",
    "Stress_Index",
    "GPA",
    "Semester_GPA",
    "CGPA",
]

CAT_COLS = [
    "Gender",
    "Internet_Access",
    "Part_Time_Job",
    "Scholarship",
    "Semester",
    "Department",
    "Parental_Education",
]

FEATURE_COLS = NUM_COLS + CAT_COLS
TARGET_COL = "Dropout"

# Student Dropout Prediction Dataset
*Predict student dropout using academic, demographic, and behavioral features*

## 1. Deskripsi Proyek
Proyek Ujian Akhir Pembelajaran Mesin ini mengembangkan aplikasi AI berbasis web menggunakan **Streamlit** untuk memprediksi risiko mahasiswa mengalami putus kuliah (*student dropout*) berdasarkan 17 fitur akademik, demografis, dan perilaku.

- **Jenis Data:** Data Tabel (Numerik & Kategorikal)
- **Berkas Dataset:** `assets/dataset/student_dropout_dataset_v3.csv` (10.000 baris asli, 19 kolom: 17 fitur + `Student_ID` + target `Dropout`)
- **Sumber Dataset:** Kaggle — *Student Dropout Prediction Dataset*
- **Prapemrosesan & Augmentasi:** Nilai hilang (*missing values*) ditangani dengan imputasi median (numerik) dan modus (kategorikal). Pembagian *train/test* (80:20) dilakukan sebelum augmentasi untuk mencegah *data leakage*, kemudian data latih diaugmentasi menjadi 18.000 baris (berimbang 9.000 kelas `0` dan 9.000 kelas `1`) sehingga total keseluruhan data mencapai **20.000 baris** sesuai kriteria modul.

## 2. Struktur Folder Proyek
```text
student-dropout-prediction/
├── .streamlit/
│   └── config.toml
├── assets/
│   └── dataset/
│       ├── sample_batch_input.csv
│       └── student_dropout_dataset_v3.csv
├── models/
│   ├── metrics_comparison.json
│   ├── model_fnn_mlp.joblib
│   └── model_random_forest.joblib
├── notebooks/
│   ├── 01_eda_dan_preprocessing.ipynb
│   ├── 02_training_model_1.ipynb
│   ├── 03_training_model_2.ipynb
│   └── 04_evaluasi_perbandingan_model.ipynb
├── results/
│   ├── confusion_matrix.png
│   ├── feature_importance.png
│   └── perbandingan_model.png
├── utils/
│   ├── __init__.py
│   ├── config.py
│   ├── evaluation.py
│   ├── predict.py
│   ├── preprocessing.py
│   └── train.py
├── .gitignore
├── LICENSE
├── README.md
├── app.py
└── requirements.txt
```

## 3. Langkah-langkah Instalasi

### Menjalankan di Windows (Termasuk Path Berspasi)
```powershell
cd "C:\Users\ASUS\AppData\Roaming\Microsoft\Windows\Start Menu\Programs\Visual Studio Code\student-dropout-prediction"
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install --only-binary=:all: -r requirements.txt
streamlit run app.py
```

### Melatih Ulang Model (Opsional)
Model terlatih sudah tersedia di folder `models/`. Untuk melatih ulang dari awal:
```powershell
python -m utils.train
```

## 4. Deskripsi Model
1. **Feedforward Neural Network (MLPClassifier):** Arsitektur jaringan saraf tiruan dengan dua *hidden layer* `(64, 32)`, fungsi aktivasi `ReLU`, optimizer `Adam`, regularisasi L2 (`alpha=0.01`), dan *early stopping*.
2. **Random Forest Classifier:** Model *ensemble* berbasis 150 pohon keputusan dengan `max_depth=10`, `min_samples_split=6`, `min_samples_leaf=3`, dan `class_weight='balanced'`.

## 5. Hasil dan Analisis
Evaluasi dilakukan pada **2.000 data uji asli** (murni tanpa augmentasi):

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Feedforward Neural Network (MLP) | 0.7130 | 0.4107 | 0.5032 | 0.4523 | 0.7004 |
| Random Forest | 0.7580 | 0.4903 | 0.6985 | 0.5762 | 0.8050 |

![Perbandingan Model](results/perbandingan_model.png)
![Confusion Matrix](results/confusion_matrix.png)
![Feature Importance](results/feature_importance.png)

**Analisis Singkat:**
- **Random Forest** mengungguli **Feedforward Neural Network (MLP)** pada seluruh metrik evaluasi utama, terutama pada **Recall** dan **ROC-AUC**, sehingga lebih efektif mendeteksi mahasiswa yang berisiko mengalami *dropout*.
- Fitur akademik (`GPA`, `Semester_GPA`, `CGPA`) serta perilaku (`Attendance_Rate`, `Study_Hours_per_Day`, `Stress_Index`) menjadi faktor paling berpengaruh terhadap prediksi *dropout*.

## 6. Tautan Demo Langsung
- **Live Demo (Streamlit Community Cloud):** [Tambahkan tautan aplikasi Streamlit Anda setelah deploy]

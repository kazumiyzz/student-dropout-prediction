"""Aplikasi Web AI — Student Dropout Prediction (Streamlit)."""

import json
import pandas as pd
import streamlit as st

from utils.config import METRICS_PATH, RESULTS_DIR, SAMPLE_BATCH_PATH
from utils.predict import MODEL_REGISTRY, load_model, predict_batch, predict_single

st.set_page_config(
    page_title="Student Dropout Prediction",
    page_icon="🎓",
    layout="wide",
)

st.title("🎓 Student Dropout Prediction")
st.caption(
    "Predict student dropout using academic, demographic, and behavioral features — "
    "Ujian Akhir Pembelajaran Mesin"
)


@st.cache_resource
def get_cached_model(model_name: str):
    return load_model(model_name)


tab_prediksi, tab_batch, tab_perbandingan, tab_tentang = st.tabs(
    [
        "Prediksi Mahasiswa",
        "Prediksi Batch (CSV)",
        "Perbandingan Model",
        "Tentang Proyek",
    ]
)

with tab_prediksi:
    st.subheader("Simulasi Prediksi Risiko Dropout Mahasiswa")
    model_choice = st.selectbox(
        "Pilih Model Prediksi:",
        list(MODEL_REGISTRY.keys()),
        help="Random Forest memiliki ROC-AUC dan F1-Score lebih tinggi pada evaluasi data uji.",
    )

    with st.form("student_dropout_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**Data Demografis & Finansial**")
            age = st.number_input("Usia (Age)", min_value=17.0, max_value=35.0, value=21.0, step=0.5)
            gender = st.selectbox("Jenis Kelamin (Gender)", ["Female", "Male"])
            family_income = st.number_input(
                "Pendapatan Keluarga (Family_Income)",
                min_value=10000.0,
                max_value=350000.0,
                value=35000.0,
                step=1000.0,
            )
            parental_education = st.selectbox(
                "Pendidikan Orang Tua (Parental_Education)",
                ["High School", "Bachelor", "Master", "PhD"],
            )
            scholarship = st.selectbox("Beasiswa (Scholarship)", ["No", "Yes"])
            part_time_job = st.selectbox("Kerja Paruh Waktu (Part_Time_Job)", ["No", "Yes"])

        with col2:
            st.markdown("**Data Perilaku & Lingkungan**")
            internet_access = st.selectbox("Akses Internet (Internet_Access)", ["Yes", "No"])
            study_hours = st.slider(
                "Jam Belajar per Hari (Study_Hours_per_Day)",
                min_value=0.5,
                max_value=9.0,
                value=4.0,
                step=0.1,
            )
            attendance_rate = st.slider(
                "Tingkat Kehadiran % (Attendance_Rate)",
                min_value=35.0,
                max_value=100.0,
                value=82.0,
                step=0.5,
            )
            assignment_delay = st.slider(
                "Keterlambatan Tugas dalam Hari (Assignment_Delay_Days)",
                min_value=0,
                max_value=8,
                value=1,
            )
            travel_time = st.slider(
                "Waktu Tempuh ke Kampus dalam Menit (Travel_Time_Minutes)",
                min_value=5.0,
                max_value=75.0,
                value=30.0,
                step=1.0,
            )
            stress_index = st.slider(
                "Indeks Stres (Stress_Index, 1-10)",
                min_value=1.0,
                max_value=10.0,
                value=5.5,
                step=0.1,
            )

        with col3:
            st.markdown("**Data Akademik**")
            department = st.selectbox(
                "Jurusan (Department)",
                ["CS", "Engineering", "Science", "Business", "Arts"],
            )
            semester = st.selectbox(
                "Tingkat / Tahun Kuliah (Semester)",
                ["Year 1", "Year 2", "Year 3", "Year 4"],
            )
            gpa = st.slider("GPA", min_value=0.0, max_value=4.0, value=2.40, step=0.05)
            semester_gpa = st.slider(
                "Semester GPA", min_value=0.0, max_value=4.0, value=2.35, step=0.05
            )
            cgpa = st.slider("CGPA", min_value=0.0, max_value=4.0, value=2.35, step=0.05)

        submitted = st.form_submit_button("Prediksi Risiko Dropout", type="primary")

    if submitted:
        input_data = {
            "Age": age,
            "Gender": gender,
            "Family_Income": family_income,
            "Internet_Access": internet_access,
            "Study_Hours_per_Day": study_hours,
            "Attendance_Rate": attendance_rate,
            "Assignment_Delay_Days": assignment_delay,
            "Travel_Time_Minutes": travel_time,
            "Part_Time_Job": part_time_job,
            "Scholarship": scholarship,
            "Stress_Index": stress_index,
            "GPA": gpa,
            "Semester_GPA": semester_gpa,
            "CGPA": cgpa,
            "Semester": semester,
            "Department": department,
            "Parental_Education": parental_education,
        }

        model = get_cached_model(model_choice)
        pred_class, prob_dropout = predict_single(model, input_data)

        st.divider()
        m1, m2, m3 = st.columns(3)
        status_label = "Berisiko Dropout (1)" if pred_class == 1 else "Aman / Tidak Dropout (0)"
        if prob_dropout >= 0.65:
            risk_label = "Tinggi"
        elif prob_dropout >= 0.35:
            risk_label = "Sedang"
        else:
            risk_label = "Rendah"

        m1.metric("Hasil Prediksi", status_label)
        m2.metric("Probabilitas Dropout", f"{prob_dropout * 100:.2f}%")
        m3.metric("Tingkat Risiko", risk_label)

        if pred_class == 1:
            st.error(
                f"Model **{model_choice}** memprediksi mahasiswa ini **berisiko mengalami dropout**. "
                "Disarankan melakukan konseling akademik, pemantauan kehadiran, serta evaluasi beban kerja/stres."
            )
        else:
            st.success(
                f"Model **{model_choice}** memprediksi mahasiswa ini **cenderung bertahan (tidak dropout)**. "
                "Tetap pertahankan konsistensi kehadiran, jam belajar, dan capaian IPK."
            )

with tab_batch:
    st.subheader("Prediksi Massal Menggunakan File CSV")
    st.write(
        "Unggah file CSV dengan struktur kolom seperti `student_dropout_dataset_v3.csv` "
        "(atau gunakan contoh file bawaan di `assets/dataset/sample_batch_input.csv`)."
    )
    if SAMPLE_BATCH_PATH.exists():
        st.download_button(
            "Unduh Contoh CSV Uji (sample_batch_input.csv)",
            data=SAMPLE_BATCH_PATH.read_bytes(),
            file_name="sample_batch_input.csv",
            mime="text/csv",
        )

    batch_model_choice = st.selectbox(
        "Model untuk Prediksi Batch:",
        list(MODEL_REGISTRY.keys()),
        key="batch_model_select",
    )
    uploaded_csv = st.file_uploader("Unggah file CSV", type=["csv"])

    if uploaded_csv is not None:
        df_upload = pd.read_csv(uploaded_csv)
        st.write(f"Jumlah baris diunggah: **{len(df_upload)}**")
        try:
            model = get_cached_model(batch_model_choice)
            df_result = predict_batch(model, df_upload)
            st.dataframe(df_result.head(20), use_container_width=True)
            csv_out = df_result.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Unduh Hasil Prediksi (.csv)",
                data=csv_out,
                file_name="hasil_prediksi_student_dropout.csv",
                mime="text/csv",
                type="primary",
            )
        except Exception as exc:
            st.error(f"Gagal memproses CSV: {exc}")

with tab_perbandingan:
    st.subheader("Perbandingan Kinerja Dua Model pada Data Uji Asli (2.000 Data)")
    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            metrics_data = json.load(f)
        st.dataframe(pd.DataFrame(metrics_data), use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    comp_img = RESULTS_DIR / "perbandingan_model.png"
    cm_img = RESULTS_DIR / "confusion_matrix.png"
    fi_img = RESULTS_DIR / "feature_importance.png"

    if comp_img.exists():
        c1.image(str(comp_img), caption="Perbandingan Metrik Evaluasi", use_container_width=True)
    if cm_img.exists():
        c2.image(str(cm_img), caption="Confusion Matrix Kedua Model", use_container_width=True)
    if fi_img.exists():
        st.image(str(fi_img), caption="Top 12 Fitur Paling Berpengaruh (Random Forest)", use_container_width=True)

with tab_tentang:
    st.subheader("Tentang Proyek")
    st.markdown(
        """
        **Judul Proyek:** Student Dropout Prediction Dataset — *Predict student dropout using academic, demographic, and behavioral features*

        - **Jenis Data:** Data Tabel (Numerik & Kategorikal)
        - **Dataset Asli:** `assets/dataset/student_dropout_dataset_v3.csv` — 10.000 baris, 19 kolom (17 fitur + `Student_ID` + target `Dropout`)
        - **Strategi Augmentasi:** *Train/Test split* (80:20) dilakukan terlebih dahulu, lalu data latih diaugmentasi (oversampling berimbang + Gaussian noise 3% standar deviasi) menjadi 18.000 baris sehingga total data mencapai **20.000 baris** tanpa *data leakage* pada 2.000 data uji asli.
        - **Model yang Dibandingkan:**
          1. **Feedforward Neural Network (MLPClassifier):** Hidden layers `(64, 32)`, aktivasi ReLU, optimizer Adam, regularisasi L2 (`alpha=0.01`), *early stopping*.
          2. **Random Forest Classifier:** 150 pohon keputusan, `max_depth=10`, `class_weight='balanced'`.
        """
    )

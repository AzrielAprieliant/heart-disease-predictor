import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load("heart_model.joblib")

st.set_page_config(page_title="Heart Disease Predictor", page_icon="❤️")
st.title("❤️ Prediksi Risiko Penyakit Jantung")
st.write("Masukkan data klinis pasien untuk melihat hasil prediksi model Random Forest.")

# Bagi input jadi 2 kolom biar rapi
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Usia (age)", min_value=1, max_value=120, value=50)
    sex = st.selectbox("Jenis Kelamin (sex)", [0, 1], format_func=lambda x: "Perempuan (0)" if x == 0 else "Laki-laki (1)")
    cp = st.selectbox("Tipe Nyeri Dada (cp)", [0, 1, 2, 3], format_func=lambda x: {
        0: "0 - Typical Angina",
        1: "1 - Atypical Angina",
        2: "2 - Non-anginal Pain",
        3: "3 - Asymptomatic"
    }[x])
    trestbps = st.number_input("Tekanan Darah Istirahat (trestbps)", min_value=50, max_value=250, value=120)
    chol = st.number_input("Kolesterol (chol, mg/dl)", min_value=100, max_value=600, value=200)
    fbs = st.selectbox("Gula Darah Puasa > 120 mg/dl (fbs)", [0, 1], format_func=lambda x: "Tidak (0)" if x == 0 else "Ya (1)")
    restecg = st.selectbox("Hasil EKG Istirahat (restecg)", [0, 1, 2])

with col2:
    thalach = st.number_input("Detak Jantung Maksimum (thalach)", min_value=50, max_value=250, value=150)
    exang = st.selectbox("Angina Saat Olahraga (exang)", [0, 1], format_func=lambda x: "Tidak (0)" if x == 0 else "Ya (1)")
    oldpeak = st.number_input("ST Depression (oldpeak)", min_value=0.0, max_value=10.0, value=1.0, step=0.1)
    slope = st.selectbox("Slope ST Segment (slope)", [0, 1, 2])
    ca = st.selectbox("Jumlah Pembuluh Utama (ca)", [0, 1, 2, 3, 4])
    thal = st.selectbox("Thalassemia (thal)", [0, 1, 2, 3])

# Tombol prediksi
if st.button("Prediksi Sekarang", type="primary"):
    input_data = pd.DataFrame([{
        "age": age,
        "sex": sex,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalach": thalach,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope": slope,
        "ca": ca,
        "thal": thal
    }])

    prediksi = model.predict(input_data)[0]
    probabilitas = model.predict_proba(input_data)[0][1] * 100

    st.divider()
    if prediksi == 1:
        st.error(f"**Hasil: Berisiko Penyakit Jantung** (Probabilitas: {probabilitas:.2f}%)")
    else:
        st.success(f"**Hasil: Tidak Terdeteksi Risiko Penyakit Jantung** (Probabilitas risiko: {probabilitas:.2f}%)")

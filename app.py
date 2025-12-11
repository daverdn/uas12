import streamlit as st
import joblib
import pandas as pd

# 1. Load Model
@st.cache_resource # Dipakai agar model hanya di-load sekali
def load_model():
    try:
        # PASTIKAN NAMA FILE MODEL LO ADALAH 'random_forest_model.pkl'
        model = joblib.load('random_forest_model.pkl')
        return model
    except FileNotFoundError:
        st.error("ERROR: File 'random_forest_model.pkl' tidak ditemukan. Pastikan file berada di direktori yang sama.")
        return None

model = load_model()

# --- PENTING: Urutan Fitur ---
# Ganti list di bawah ini dengan nama kolom fitur lo. URUTANNYA HARUS SAMA PERSIS!
FEATURE_COLUMNS = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']

# --- KONFIGURASI TAMPILAN (FRONTEND) STREAMLIT ---
st.set_page_config(page_title="Prediksi Diabetes - Streamlit", layout="wide")
st.title("🏥 Aplikasi Prediksi Diabetes")
st.markdown("---")

if model is None:
    st.warning("Aplikasi tidak bisa berjalan tanpa model. Mohon cek error di atas.")

else:
    st.header("Input Data Pasien")
    
    # Membuat form input data
    with st.form("prediction_form"):
        # Kita pakai layout kolom untuk tampilan lebih rapi
        col1, col2 = st.columns(2)
        
        # Kolom 1
        with col1:
            # Pastikan variabel ini sesuai dengan nama kolom di FEATURE_COLUMNS
            Glucose = st.number_input('Glukosa (mg/dL)', min_value=0.0, value=100.0)
            BloodPressure = st.number_input('Tekanan Darah (mmHg)', min_value=0.0, value=70.0)
            SkinThickness = st.number_input('Ketebalan Kulit', min_value=0.0, value=20.0)
            Insulin = st.number_input('Insulin (mu/mL)', min_value=0.0, value=100.0)

        # Kolom 2
        with col2:
            BMI = st.number_input('BMI', min_value=0.0, value=25.0)
            DiabetesPedigreeFunction = st.number_input('DPF (Fungsi Silsilah Diabetes)', min_value=0.0, value=0.3)
            Age = st.number_input('Umur (tahun)', min_value=1, value=30)
            
        # Tombol Submit
        submit_button = st.form_submit_button("Prediksi")

    # Logika Prediksi ketika tombol ditekan
    if submit_button:
        # Susun data sesuai urutan FEATURE_COLUMNS
        input_data = [
            Glucose, BloodPressure, SkinThickness, Insulin, 
            BMI, DiabetesPedigreeFunction, Age
        ]
        
        # Buat DataFrame
        final_features = pd.DataFrame([input_data], columns=FEATURE_COLUMNS)

        # Lakukan Prediksi
        prediction = model.predict(final_features)[0]
        prediction_proba = model.predict_proba(final_features)[0]
        
        st.subheader("📊 Hasil Prediksi")
        
        if prediction == 1:
            st.error(f"Prediksi: BERDIAMETER POSITIF (Kemungkinan Diabetes)")
            # Kita kasih juga probabilitas biar lebih kritis
            st.metric("Probabilitas Positif", f"{prediction_proba[1]*100:.2f}%")
            st.warning("Hasil ini bersifat prediktif. Konsultasi medis disarankan.")
        else:
            st.success(f"Prediksi: BERDIAMETER NEGATIF (Kemungkinan Tidak Diabetes)")
            st.metric("Probabilitas Negatif", f"{prediction_proba[0]*100:.2f}%")
            st.info("Kesehatan tetap harus dijaga!")
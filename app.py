import streamlit as st
import prediction_functions

st.set_page_config(
    page_title="Multiple Disease Prediction System",
    page_icon="⚕️",
    layout="wide",
)

st.sidebar.title("Disease Prediction System")
st.sidebar.write("Select a disease to predict:")
app_mode = st.sidebar.radio(
    "Navigation",
    ["Diabetes", "Heart Disease", "Parkinson's Disease"],
)

st.sidebar.divider()
st.sidebar.info("⚠️ For educational purposes only. This system is not a medical diagnosis and should not replace advice from a qualified healthcare professional.")
st.sidebar.info("Developed for Final Year College Project")

if app_mode == "Diabetes":
    st.title("🩸 Diabetes Prediction using Random Forest")
    st.write("Enter the clinical data to get a machine-learning prediction.")

    col1, col2, col3 = st.columns(3)
    with col1:
        pregnancies = st.number_input("Pregnancies", min_value=0.0, max_value=20.0, value=1.0)
        skin_thickness = st.number_input("Skin Thickness", min_value=0.0, max_value=100.0, value=20.0)
        diabetes_pedigree = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.5)
    with col2:
        glucose = st.number_input("Glucose", min_value=0.0, max_value=250.0, value=120.0)
        insulin = st.number_input("Insulin", min_value=0.0, max_value=900.0, value=80.0)
        age = st.number_input("Age", min_value=1.0, max_value=120.0, value=30.0)
    with col3:
        blood_pressure = st.number_input("Blood Pressure", min_value=0.0, max_value=250.0, value=70.0)
        bmi = st.number_input("BMI", min_value=0.0, max_value=80.0, value=25.0)

    if st.button("Predict Diabetes"):
        try:
            result = prediction_functions.predict_diabetes(
                pregnancies, glucose, blood_pressure, skin_thickness,
                insulin, bmi, diabetes_pedigree, age
            )
            st.divider()
            if result == "Disease Detected":
                st.error("⚠️ The model predicts a higher likelihood of Diabetes.")
            else:
                st.success("✅ The model predicts a lower likelihood of Diabetes.")
            st.info("This is a machine-learning prediction, not a medical diagnosis.")
        except Exception as exc:
            st.error(f"Prediction error: {exc}")

elif app_mode == "Heart Disease":
    st.title("🫀 Heart Disease Prediction using Logistic Regression")
    st.write("Enter the clinical data to get a machine-learning prediction.")

    col1, col2, col3 = st.columns(3)
    with col1:
        age = st.number_input("Age", min_value=1.0, max_value=120.0, value=40.0)
        trestbps = st.number_input("Resting Blood Pressure (trestbps)", min_value=50.0, max_value=250.0, value=120.0)
        restecg = st.selectbox("Resting ECG results (restecg)", [0, 1, 2])
        oldpeak = st.number_input("ST Depression (oldpeak)", min_value=0.0, max_value=10.0, value=1.0)
        thal = st.selectbox("Thal", [0, 1, 2, 3])
    with col2:
        sex = st.selectbox("Sex", [0, 1], format_func=lambda x: "Female (0)" if x == 0 else "Male (1)")
        chol = st.number_input("Cholesterol (chol)", min_value=50.0, max_value=700.0, value=200.0)
        thalach = st.number_input("Maximum Heart Rate (thalach)", min_value=50.0, max_value=250.0, value=150.0)
        slope = st.selectbox("Slope of ST segment (slope)", [0, 1, 2])
    with col3:
        cp = st.selectbox("Chest Pain Type (cp)", [0, 1, 2, 3])
        fbs = st.selectbox("Fasting Blood Sugar > 120", [0, 1])
        exang = st.selectbox("Exercise Induced Angina", [0, 1])
        ca = st.selectbox("Number of Major Vessels (ca)", [0, 1, 2, 3, 4])

    if st.button("Predict Heart Disease"):
        try:
            result = prediction_functions.predict_heart_disease(
                age, sex, cp, trestbps, chol, fbs, restecg,
                thalach, exang, oldpeak, slope, ca, thal
            )
            st.divider()
            if result == "Disease Detected":
                st.error("⚠️ The model predicts a higher likelihood of Heart Disease.")
            else:
                st.success("✅ The model predicts a lower likelihood of Heart Disease.")
            st.info("This is a machine-learning prediction, not a medical diagnosis.")
        except Exception as exc:
            st.error(f"Prediction error: {exc}")

elif app_mode == "Parkinson's Disease":
    st.title("🧠 Parkinson's Disease Prediction using SVM")
    st.write("Enter the voice measurement features to get a machine-learning prediction.")

    # Parkinson's values are normally obtained from voice-analysis software.
    # The ranges below prevent accidental invalid entries while keeping the UI usable.
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        fo = st.number_input("MDVP:Fo(Hz)", min_value=0.0, value=120.0)
        jitter_abs = st.number_input("MDVP:Jitter(Abs)", min_value=0.0, format="%.7f", value=0.0001)
        shimmer = st.number_input("MDVP:Shimmer", min_value=0.0, format="%.5f", value=0.04)
        apq5 = st.number_input("Shimmer:APQ5", min_value=0.0, format="%.5f", value=0.03)
        hnr = st.number_input("HNR", min_value=0.0, value=20.0)
        spread2 = st.number_input("spread2", value=0.25, format="%.6f")
    with col2:
        fhi = st.number_input("MDVP:Fhi(Hz)", min_value=0.0, value=150.0)
        rap = st.number_input("MDVP:RAP", min_value=0.0, format="%.5f", value=0.005)
        shimmer_db = st.number_input("MDVP:Shimmer(dB)", min_value=0.0, format="%.5f", value=0.4)
        apq = st.number_input("MDVP:APQ", min_value=0.0, format="%.5f", value=0.03)
        rpde = st.number_input("RPDE", min_value=0.0, max_value=2.0, value=0.4)
        d2 = st.number_input("D2", min_value=0.0, value=2.3)
    with col3:
        flo = st.number_input("MDVP:Flo(Hz)", min_value=0.0, value=100.0)
        ppq = st.number_input("MDVP:PPQ", min_value=0.0, format="%.5f", value=0.005)
        apq3 = st.number_input("Shimmer:APQ3", min_value=0.0, format="%.5f", value=0.02)
        dda = st.number_input("Shimmer:DDA", min_value=0.0, format="%.5f", value=0.06)
        dfa = st.number_input("DFA", min_value=0.0, max_value=2.0, value=0.8)
        ppe = st.number_input("PPE", min_value=0.0, max_value=2.0, value=0.3)
    with col4:
        jitter_pct = st.number_input("MDVP:Jitter(%)", min_value=0.0, format="%.5f", value=0.007)
        jitter_ddp = st.number_input("Jitter:DDP", min_value=0.0, format="%.5f", value=0.01)
        nhr = st.number_input("NHR", min_value=0.0, max_value=2.0, format="%.5f", value=0.02)
        spread1 = st.number_input("spread1", value=-4.8, format="%.6f")

    if st.button("Predict Parkinson's"):
        try:
            result = prediction_functions.predict_parkinsons(
                fo, fhi, flo, jitter_pct, jitter_abs, rap, ppq, jitter_ddp,
                shimmer, shimmer_db, apq3, apq5, apq, dda, nhr, hnr,
                rpde, dfa, spread1, spread2, d2, ppe
            )
            st.divider()
            if result == "Disease Detected":
                st.error("⚠️ The model predicts a higher likelihood of Parkinson's Disease.")
            else:
                st.success("✅ The model predicts a lower likelihood of Parkinson's Disease.")
            st.info("This is a machine-learning prediction, not a medical diagnosis.")
        except Exception as exc:
            st.error(f"Prediction error: {exc}")

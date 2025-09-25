import streamlit as st
import joblib
import pandas as pd
import os

st.set_page_config(page_title="Heart Disease Predictor", layout="centered")
st.title("Heart Disease Risk Predictor")

# User inputs
age = st.number_input("Age", min_value=1, max_value=120, value=50)
sex = st.selectbox("Sex (0 = female, 1 = male)", [0,1])
cp = st.selectbox("Chest pain type (0-3)", [0,1,2,3])
trestbps = st.number_input("Resting blood pressure", value=120)
chol = st.number_input("Cholesterol", value=240)
fbs = st.selectbox("Fasting blood sugar > 120 mg/dl (1 = true)", [0,1])
restecg = st.selectbox("Resting ECG (0,1,2)", [0,1,2])
thalach = st.number_input("Max heart rate achieved", value=150)
exang = st.selectbox("Exercise induced angina (1 = yes)", [0,1])
oldpeak = st.number_input("ST depression (oldpeak)", value=1.0, format="%.2f")
slope = st.selectbox("Slope (0-2)", [0,1,2])
ca = st.number_input("Number of major vessels (0-3)", min_value=0, max_value=3, value=0)
thal = st.selectbox("Thal (1,2,3)", [1,2,3])

# Collect into DataFrame
input_df = pd.DataFrame([{
    'age': age, 'sex': sex, 'cp': cp, 'trestbps': trestbps,
    'chol': chol, 'fbs': fbs, 'restecg': restecg, 'thalach': thalach,
    'exang': exang, 'oldpeak': oldpeak, 'slope': slope, 'ca': ca, 'thal': thal
}])

# Load model from ../models/final_model_dedup.pkl
base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
model_path = os.path.join(base_dir, "models", "final_model_dedup.pkl")
pipe = joblib.load(model_path)

if st.button("Predict"):
    proba = pipe.predict_proba(input_df)[:,1][0]
    pred = pipe.predict(input_df)[0]
    st.write(f"Predicted probability of disease: {proba:.2f}")
    st.write("Prediction (0 = no disease, 1 = disease):", int(pred))

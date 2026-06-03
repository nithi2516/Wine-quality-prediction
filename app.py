import streamlit as st
import numpy as np
import joblib

model = joblib.load("model/model.pkl")
scaler = joblib.load("model/scaler.pkl")
features = joblib.load("model/features.pkl")

st.title("🍷 Wine Quality Predictor")

st.write("Enter chemical properties:")

inputs = []

for f in features:
    inputs.append(st.number_input(f, value=0.0))

if st.button("Predict"):
    X = np.array(inputs).reshape(1, -1)
    X = scaler.transform(X)

    result = model.predict(X)[0]

    if result == 1:
        st.success("High Quality Wine 🍷")
    else:
        st.error("Low Quality Wine ❌")
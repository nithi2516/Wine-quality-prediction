import streamlit as st
import numpy as np
import pandas as pd
import joblib
import plotly.graph_objects as go
import plotly.express as px

st.set_page_config(
    page_title="Wine Quality Analytics",
    layout="wide"
)

# Load model
model = joblib.load("model/model.pkl")
scaler = joblib.load("model/scaler.pkl")
features = joblib.load("model/features.pkl")

st.title("🍷 Wine Quality Analytics Dashboard")

# KPI Row
k1, k2, k3, k4 = st.columns(4)

k1.metric("Model", "Random Forest")
k2.metric("Features", len(features))
k3.metric("Prediction", "Binary")
k4.metric("Status", "Ready")

st.divider()

left, right = st.columns([1, 1])

with left:

    st.subheader("Wine Characteristics")

    fixed_acidity = st.slider("Fixed Acidity", 4.0, 16.0, 7.4)
    volatile_acidity = st.slider("Volatile Acidity", 0.1, 1.6, 0.5)
    citric_acid = st.slider("Citric Acid", 0.0, 1.0, 0.3)
    residual_sugar = st.slider("Residual Sugar", 0.5, 16.0, 2.5)
    chlorides = st.slider("Chlorides", 0.01, 0.7, 0.08)
    free_so2 = st.slider("Free Sulfur Dioxide", 1.0, 80.0, 15.0)
    total_so2 = st.slider("Total Sulfur Dioxide", 5.0, 300.0, 46.0)
    density = st.slider("Density", 0.990, 1.005, 0.996)
    ph = st.slider("pH", 2.5, 4.5, 3.3)
    sulphates = st.slider("Sulphates", 0.2, 2.0, 0.65)
    alcohol = st.slider("Alcohol", 8.0, 15.0, 10.5)

    predict = st.button("Analyze Wine")

with right:

    st.subheader("Prediction Result")

    if predict:

        values = np.array([
            fixed_acidity,
            volatile_acidity,
            citric_acid,
            residual_sugar,
            chlorides,
            free_so2,
            total_so2,
            density,
            ph,
            sulphates,
            alcohol
        ]).reshape(1, -1)

        scaled = scaler.transform(values)

        pred = model.predict(scaled)[0]

        prob = model.predict_proba(scaled)[0][1]

        quality_score = round(prob * 100, 2)

        if pred == 1:
            st.success("High Quality Wine")
        else:
            st.warning("Low Quality Wine")

        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=quality_score,
                title={"text": "Wine Quality Score"},
                gauge={
                    "axis": {"range": [0, 100]}
                }
            )
        )

        st.plotly_chart(fig, use_container_width=True)

        probability_df = pd.DataFrame({
            "Class": ["Low Quality", "High Quality"],
            "Probability": [
                round((1 - prob) * 100, 2),
                round(prob * 100, 2)
            ]
        })

        fig2 = px.bar(
            probability_df,
            x="Class",
            y="Probability",
            title="Prediction Confidence"
        )

        st.plotly_chart(fig2, use_container_width=True)

st.divider()

st.subheader("Feature Overview")

feature_df = pd.DataFrame({
    "Feature": features
})

st.dataframe(
    feature_df,
    use_container_width=True
)

import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# Load trained model
model = joblib.load("ripplemap_model.pkl")

st.set_page_config(
    page_title="RippleMap AI",
    page_icon="🌍",
    layout="wide"
)

st.title("🌍 RippleMap AI")
st.subheader("AI-Powered Cascading Urban Disruption Prediction")

st.markdown("""
Analyze simulated urban conditions and predict
potential cascading disruption risks.
""")

st.sidebar.header("Urban Conditions")

area = st.sidebar.slider("Area ID", 1, 8, 1)
rainfall = st.sidebar.slider("Rainfall (mm)", 0, 200, 100)
drainage = st.sidebar.slider("Drainage Risk", 0.0, 1.0, 0.5)
traffic = st.sidebar.slider("Traffic Density", 0, 100, 50)
power = st.sidebar.slider("Power Dependency", 0.0, 1.0, 0.5)
population = st.sidebar.slider(
    "Population Density", 100, 10000, 5000
)
connectivity = st.sidebar.slider(
    "Road Connectivity", 0.0, 1.0, 0.5
)

if st.button("Predict Urban Risk"):

    sample = pd.DataFrame([{
        "area_id": area,
        "rainfall_mm": rainfall,
        "drainage_risk": drainage,
        "traffic_density": traffic,
        "power_dependency": power,
        "population_density": population,
        "road_connectivity": connectivity
    }])

    probability = model.predict_proba(sample)[0][1]
    prediction = model.predict(sample)[0]

    st.divider()
    st.subheader("AI Prediction Results")

    st.metric(
        "Predicted Risk Probability",
        f"{probability * 100:.2f}%"
    )

    if prediction == 1:
        st.error("Predicted Category: HIGH RISK")
    else:
        st.success("Predicted Category: LOW RISK")

    st.progress(float(probability))

    st.subheader("Input Conditions")
    st.dataframe(sample, use_container_width=True)

    st.caption(
        "Demonstration based on a synthetic dataset. "
        "Not validated for real-world emergency decisions."
    )

st.divider()
st.subheader("About RippleMap AI")

st.write("""
RippleMap AI explores how rainfall, drainage,
traffic, power dependency, population density
and road connectivity may contribute to cascading
urban disruption risk.
""")

st.info("Developed by Sowmya | AI & Data Science")


import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(
    page_title="RippleMap AI",
    page_icon="🌍",
    layout="wide"
)

@st.cache_resource
def train_model():
    data = pd.read_csv("ripplemap_dataset.csv")

    features = [
        "area_id",
        "rainfall_mm",
        "drainage_risk",
        "traffic_density",
        "power_dependency",
        "population_density",
        "road_connectivity"
    ]

    X = data[features]
    y = data["cascade_risk"]

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    model.fit(X, y)

    return model, features


st.title("🌍 RippleMap AI")

st.subheader(
    "AI-Powered Cascading Urban Disruption Prediction"
)

st.markdown("""
Analyze simulated urban conditions and predict
potential cascading disruption risks.
""")

try:
    model, features = train_model()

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

        prediction = model.predict(sample)[0]
        probabilities = model.predict_proba(sample)[0]

        classes = list(model.classes_)

        high_class = next(
            (
                c for c in classes
                if str(c).strip().lower() in
                ["1", "high", "high risk", "high_risk"]
            ),
            classes[-1]
        )

        high_index = classes.index(high_class)
        probability = probabilities[high_index]

        st.divider()
        st.subheader("AI Prediction Results")

        st.metric(
            "Predicted Risk Probability",
            f"{probability * 100:.2f}%"
        )

        if prediction == high_class:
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

    st.info(
        "Developed by Sowmya | AI & Data Science"
    )

except Exception as e:
    st.error("Unable to load the dataset or train the model.")
    st.write(str(e))

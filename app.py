
import streamlit as st
import joblib
import pandas as pd

st.set_page_config(
    page_title="AI Rain Predictor",
    page_icon="🌧️",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #081426, #102b46);
    color: white;
}
.block-container {
    padding-top: 2rem;
}
h1, h2, h3, p, label {
    color: white !important;
}
[data-testid="stSidebar"] {
    background: #0b1d32;
}
[data-testid="stMetric"] {
    background: #173653;
    padding: 18px;
    border-radius: 14px;
    border: 1px solid #285477;
}
div[data-baseweb="input"] input {
    background: #eaf4ff;
    color: #102a43;
    border-radius: 8px;
}
div.stButton > button {
    background: linear-gradient(90deg, #00b4d8, #0077b6);
    color: white;
    border: none;
    border-radius: 12px;
    height: 50px;
    font-size: 17px;
    font-weight: bold;
}
div.stButton > button:hover {
    background: #0096c7;
    color: white;
}
</style>
""", unsafe_allow_html=True)

model = joblib.load("rain_model.pkl")

# Sidebar
with st.sidebar:
    st.markdown("## 🌧️ AI WEATHER")
    st.markdown("---")
    st.markdown("### Project Details")
    st.write("**Algorithm:** Random Forest")
    st.write("**Features:** 4")
    st.write("**Dataset:** 142,193 records")
    st.markdown("---")
    st.caption("AI-Based Rain Prediction System")

# Main heading
st.markdown("# 🌦️ Rain Prediction Dashboard")
st.markdown("### Intelligent Weather Prediction using Machine Learning")
st.markdown("---")

# Metrics
a, b, c = st.columns(3)
a.metric("🤖 Model", "Random Forest")
b.metric("📊 Dataset", "142,193")
c.metric("🌤️ Features", "4 Parameters")

st.markdown("---")

left, right = st.columns([1.3, 1])

with left:
    st.markdown("## 🌡️ Weather Parameters")
    st.write("Enter the weather details below.")

    humidity = st.number_input(
        "💧 Humidity (%)", 0.0, 100.0, 70.0
    )
    pressure = st.number_input(
        "🌡️ Pressure (hPa)", 850.0, 1100.0, 1010.0
    )
    temperature = st.number_input(
        "🌡️ Temperature (°C)", -10.0, 60.0, 28.0
    )
    wind_speed = st.number_input(
        "💨 Wind Speed (km/h)", 0.0, 200.0, 15.0
    )

    predict = st.button("🔍 ANALYZE WEATHER", use_container_width=True)

with right:
    st.markdown("## 📡 Prediction Panel")

    if predict:
        data = pd.DataFrame([{
            "Humidity3pm": humidity,
            "Pressure3pm": pressure,
            "Temp3pm": temperature,
            "WindSpeed3pm": wind_speed
        }])

        prediction = model.predict(data)[0]

        if prediction == "Yes":
            st.error("🌧️ RAIN EXPECTED")
            st.markdown("### Rain may occur tomorrow.")
        else:
            st.success("☀️ NO RAIN EXPECTED")
            st.markdown("### Rain is not expected tomorrow.")
    else:
        st.info("👆 Enter weather details and click Analyze Weather.")
        st.markdown("### Waiting for prediction...")

st.markdown("---")
st.caption("Built with Python • Scikit-learn • Random Forest • Streamlit")

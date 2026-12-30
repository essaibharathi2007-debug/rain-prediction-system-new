
import streamlit as st
import joblib
import pandas as pd

st.set_page_config(
    page_title="Rain Prediction System",
    page_icon="🌧️",
    layout="wide"
)

# Professional CSS
st.markdown("""
<style>
.stApp {
    background-color: #f4f7fc;
}
.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #102a43;
    text-align: center;
}
.subtitle {
    text-align: center;
    color: #627d98;
    font-size: 16px;
}
.section-title {
    color: #102a43;
    font-size: 23px;
    font-weight: 700;
}
div.stButton > button {
    background: #155eef;
    color: white;
    border-radius: 10px;
    height: 48px;
    width: 100%;
    font-size: 17px;
    font-weight: bold;
    border: none;
}
div.stButton > button:hover {
    background: #004eeb;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# Load model
model = joblib.load("rain_model.pkl")

# Header
st.markdown('<div class="main-title">🌧️ Rain Prediction System</div>',
            unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">AI-Powered Weather Prediction using Random Forest</div>',
    unsafe_allow_html=True
)

st.divider()

# Information cards
col1, col2, col3 = st.columns(3)

col1.metric("Algorithm", "Random Forest")
col2.metric("Input Features", "4")
col3.metric("Dataset Records", "142,193")

st.divider()

st.markdown('<div class="section-title">🌤️ Enter Weather Details</div>',
            unsafe_allow_html=True)

# Input fields
col1, col2 = st.columns(2)

with col1:
    humidity = st.number_input(
        "💧 Humidity (%)", 0.0, 100.0, 70.0
    )
    pressure = st.number_input(
        "🌡️ Pressure (hPa)", 850.0, 1100.0, 1010.0
    )

with col2:
    temperature = st.number_input(
        "🌡️ Temperature (°C)", -10.0, 60.0, 28.0
    )
    wind_speed = st.number_input(
        "💨 Wind Speed (km/h)", 0.0, 200.0, 15.0
    )

st.write("")

if st.button("🔍 Predict Rain"):
    data = pd.DataFrame([{
        "Humidity3pm": humidity,
        "Pressure3pm": pressure,
        "Temp3pm": temperature,
        "WindSpeed3pm": wind_speed
    }])

    prediction = model.predict(data)[0]

    st.divider()
    st.markdown("### Prediction Result")

    if prediction == "Yes":
        st.error("🌧️ YES! Rain is expected tomorrow!")
    else:
        st.success("☀️ NO! Rain is not expected tomorrow!")

st.divider()

st.caption(
    "Developed using Python | Random Forest | Streamlit"
)

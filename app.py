import streamlit as st
import joblib
import pandas as pd

st.set_page_config(
    page_title="Rain Prediction System",
    page_icon="🌧️"
)

model = joblib.load("rain_model.pkl")

st.title("🌧️ Rain Prediction System")
st.write("Predict whether it will rain tomorrow.")

st.subheader("Enter Weather Details")

humidity = st.number_input("Humidity (%)", 0.0, 100.0, 70.0)
pressure = st.number_input("Pressure (hPa)", 850.0, 1100.0, 1010.0)
temperature = st.number_input("Temperature (°C)", -10.0, 60.0, 28.0)
wind_speed = st.number_input("Wind Speed (km/h)", 0.0, 200.0, 15.0)

if st.button("Predict Rain"):
    data = pd.DataFrame([{
        "Humidity3pm": humidity,
        "Pressure3pm": pressure,
        "Temp3pm": temperature,
        "WindSpeed3pm": wind_speed
    }])

    prediction = model.predict(data)[0]

    if prediction == "Yes":
        st.error("🌧️ YES! Rain is expected tomorrow!")
    else:
        st.success("☀️ NO! Rain is not expected tomorrow!")

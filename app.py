import streamlit as st
import altair as alt
import joblib
import pandas as pd
import requests
import streamlit.components.v1 as components

st.set_page_config(page_title="AI Rain Predictor", page_icon="🌧️", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@300;400;600;700&display=swap');

.stApp {
    background: radial-gradient(900px 500px at 85% 0%, #1d3f6e 0%, transparent 65%), #0a1224;
}
.stApp, .stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp button {
    font-family: 'Sora', sans-serif;
    color: #eef4ff;
}
header[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 1120px; padding-top: 3rem; }

.hero h1 { font-size: clamp(2rem, 4.5vw, 3.4rem); font-weight: 700; letter-spacing: -0.03em; padding: 0; }
.hero p { color: #9fb4d6; font-weight: 300; margin: .5rem 0 2rem; }

[data-testid="stSidebar"] { background: #0d1830; border-right: 1px solid #22355a; }

/* Input card */
[data-testid="stForm"] {
    background: rgba(255,255,255,.04);
    border: 1px solid rgba(160,195,255,.16);
    border-radius: 24px;
    padding: 1.75rem;
}
[data-testid="stFormSubmitButton"] button {
    background: #8fd3ff;
    border: 0;
    border-radius: 999px;
    min-height: 52px;
    margin-top: .75rem;
}
[data-testid="stFormSubmitButton"] button p { color: #07142b; font-weight: 600; }
[data-testid="stLinkButton"] a p,
[data-testid="stDownloadButton"] button p,
[data-testid="stButton"] button p { color: #07142b; }
[data-testid="stLinkButton"] a,
[data-testid="stDownloadButton"] button,
[data-testid="stButton"] button { background: #8fd3ff; border: 0; border-radius: 999px; }
[data-testid="stFormSubmitButton"] button:hover { background: #b9e4ff; }

/* Result card */
.result {
    border-radius: 24px;
    padding: 2.5rem 1.5rem;
    text-align: center;
    border: 1px solid rgba(160,195,255,.16);
    background: rgba(255,255,255,.04);
}
.result.rain { background: linear-gradient(160deg, #1f4f8f, #122447); }
.result.clear { background: linear-gradient(160deg, #8a5a14, #2b2440); }
.dial {
    width: 210px; height: 210px; margin: 0 auto 1.5rem;
    border-radius: 50%;
    display: grid; place-items: center;
    background: conic-gradient(var(--c) calc(var(--v) * 1%), rgba(255,255,255,.12) 0);
}
.dial div {
    width: 180px; height: 180px; border-radius: 50%;
    background: #0d1830;
    display: flex; flex-direction: column; align-items: center; justify-content: center;
}
.dial b { font-size: 3rem; font-weight: 600; }
.dial span { font-size: .85rem; color: #9fb4d6; }
.result h2 { font-size: 1.6rem; padding: 0; }
.result p { color: #c3d3ee; margin: .5rem 0 0; }
[data-testid="stMetric"] * , [data-testid="stRadio"] p { color: #eef4ff; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return joblib.load("rain_model.pkl")


model = load_model()


@st.cache_data(ttl=900)
def fetch_weather(city):
    """Today's 3 pm readings for a city, from Open-Meteo (no API key needed)."""
    geo = requests.get("https://geocoding-api.open-meteo.com/v1/search",
                       params={"name": city, "count": 1}, timeout=10)
    geo.raise_for_status()
    results = geo.json().get("results")
    if not results:
        return None
    place = results[0]
    res = requests.get("https://api.open-meteo.com/v1/forecast", params={
        "latitude": place["latitude"],
        "longitude": place["longitude"],
        "hourly": "relative_humidity_2m,pressure_msl,temperature_2m,wind_speed_10m",
        "timezone": "auto",
        "forecast_days": 7,
    }, timeout=10)
    res.raise_for_status()
    h = res.json()["hourly"]
    days = pd.DataFrame({
        "Date": [t[:10] for t in h["time"][15::24]],
        "Humidity3pm": h["relative_humidity_2m"][15::24],
        "Pressure3pm": h["pressure_msl"][15::24],
        "Temp3pm": h["temperature_2m"][15::24],
        "WindSpeed3pm": h["wind_speed_10m"][15::24],
    }).dropna()
    return {
        "lat": place["latitude"],
        "lon": place["longitude"],
        "days": days,
        "name": f'{place["name"]}, {place.get("country", "")}',
        "humidity": float(h["relative_humidity_2m"][15]),
        "pressure": float(h["pressure_msl"][15]),
        "temperature": float(h["temperature_2m"][15]),
        "wind_speed": float(h["wind_speed_10m"][15]),
    }

with st.sidebar:
    st.markdown("## 🌧️ AI Weather")
    st.write("**Algorithm:** Random Forest")
    st.write("**Features:** 4")
    st.write("**Dataset:** 142,193 records")
    st.caption("AI-Based Rain Prediction System")

st.markdown("""
<div class="hero">
  <h1>Will it rain tomorrow?</h1>
  <p>Enter a city to load today's 3 pm readings.</p>
</div>
""", unsafe_allow_html=True)

left, right = st.columns([1.2, 1], gap="large")

for key, value in {"humidity": 70.0, "pressure": 1010.0,
                   "temperature": 28.0, "wind_speed": 15.0}.items():
    st.session_state.setdefault(key, value)

with left:
    city = st.text_input("📍 City", "Chennai").strip()
    # Fill the sliders only when the city changes, so manual edits are kept
    if city and city != st.session_state.get("loaded_city"):
        try:
            weather = fetch_weather(city)
            if weather:
                for key in ("humidity", "pressure", "temperature", "wind_speed"):
                    st.session_state[key] = weather[key]
                st.session_state.loaded_city = city
                st.caption(f'Loaded 3 pm readings for {weather["name"]}')
            else:
                st.warning("City not found. Check the spelling or set the sliders yourself.")
        except Exception:
            st.warning("Could not load live weather. Set the sliders yourself.")

    with st.form("weather"):
        humidity = st.slider("💧 Humidity (%)", 0.0, 100.0, key="humidity")
        pressure = st.slider("🧭 Pressure (hPa)", 850.0, 1100.0, key="pressure")
        temperature = st.slider("🌡️ Temperature (°C)", -10.0, 60.0, key="temperature")
        wind_speed = st.slider("💨 Wind speed (km/h)", 0.0, 200.0, key="wind_speed")
        predict = st.form_submit_button("Analyze weather", use_container_width=True)


def card(kind, value, label, color, title, text):
    st.markdown(f"""
<div class="result {kind}">
  <div class="dial" style="--v:{value}; --c:{color};">
    <div><b>{label}</b><span>chance of rain</span></div>
  </div>
  <h2>{title}</h2>
  <p>{text}</p>
</div>
""", unsafe_allow_html=True)


with right:
    if predict:
        data = pd.DataFrame([{
            "Humidity3pm": humidity,
            "Pressure3pm": pressure,
            "Temp3pm": temperature,
            "WindSpeed3pm": wind_speed,
        }])
        prediction = model.predict(data)[0]
        yes_index = list(model.classes_).index("Yes")
        chance = round(model.predict_proba(data)[0][yes_index] * 100)

        st.session_state.setdefault("history", []).insert(0, {
            "Time": pd.Timestamp.now(tz="Asia/Kolkata").strftime("%d-%m-%Y %H:%M"),
            "City": city,
            "Humidity (%)": humidity,
            "Pressure (hPa)": pressure,
            "Temp (°C)": temperature,
            "Wind (km/h)": wind_speed,
            "Rain chance (%)": chance,
            "Result": "Rain" if prediction == "Yes" else "No rain",
        })

        if prediction == "Yes":
            card("rain", chance, f"{chance}%", "#8fd3ff",
                 "🌧️ Rain expected", "Carry an umbrella tomorrow.")
        else:
            card("clear", chance, f"{chance}%", "#ffc75a",
                 "☀️ No rain expected", "Tomorrow looks dry.")
    else:
        card("", 0, "–", "#8fd3ff",
             "Ready when you are", "Adjust the sliders, then analyze the weather.")

def rain_chances(days):
    features = days[["Humidity3pm", "Pressure3pm", "Temp3pm", "WindSpeed3pm"]]
    yes = list(model.classes_).index("Yes")
    return (model.predict_proba(features)[:, yes] * 100).round()


def safe_fetch(name):
    try:
        data = fetch_weather(name)
    except Exception:
        st.warning(f"Could not load weather for {name}. Try again later.")
        return None
    if data is None:
        st.warning(f"City not found: {name}")
    return data


info = safe_fetch(city) if city else None
view = st.radio("View", ["📈 7 days", "🗺️ City map", "⚖️ Compare cities"],
                horizontal=True, label_visibility="collapsed")

if view == "📈 7 days":
    if info:
        week = info["days"].assign(**{"Rain chance (%)": rain_chances(info["days"])}).set_index("Date")
        st.markdown("**Rain chance for the day after each date**")
        data = week.reset_index()
        st.altair_chart(alt.Chart(data).mark_bar().encode(
            x=alt.X("Date:O", title=None),
            y=alt.Y("Rain chance (%):Q", scale=alt.Scale(domain=[0, 100])),
        ), use_container_width=True)
        st.markdown("**3 pm temperature (°C) and humidity (%)**")
        st.altair_chart(alt.Chart(data).transform_fold(
            ["Temp3pm", "Humidity3pm"], as_=["Reading", "Value"]
        ).mark_line(point=True).encode(
            x=alt.X("Date:O", title=None),
            y=alt.Y("Value:Q", title=None),
            color=alt.Color("Reading:N", title=None),
        ), use_container_width=True)

elif view == "🗺️ City map":
    if info:
        lat, lon = info["lat"], info["lon"]
        url = f"https://maps.google.com/maps?q={lat},{lon}&z=12&output=embed"
        st.write(f'📍 {info["name"]} (lat {lat:.2f}, lon {lon:.2f})')
        st.link_button("Open in Google Maps",
                       f"https://www.google.com/maps/search/?api=1&query={lat},{lon}")
        components.iframe(url, height=450)
    else:
        st.info("Enter a valid city name above to see its map.")

else:
    other = st.text_input("Second city", "Bengaluru").strip()
    second = safe_fetch(other) if other else None
    if info and second:
        for column, data in zip(st.columns(2), (info, second)):
            today = data["days"].iloc[:1]
            with column:
                st.subheader(data["name"])
                st.metric("Rain chance tomorrow", f"{rain_chances(today)[0]:.0f}%")
                row = today.iloc[0]
                st.write(f'Humidity: {row["Humidity3pm"]:.0f}%')
                st.write(f'Pressure: {row["Pressure3pm"]:.0f} hPa')
                st.write(f'Temperature: {row["Temp3pm"]:.1f} °C')
                st.write(f'Wind: {row["WindSpeed3pm"]:.0f} km/h')

if st.session_state.get("history"):
    st.subheader("🕘 Prediction history")
    history = pd.DataFrame(st.session_state.history)
    st.dataframe(history, hide_index=True, use_container_width=True)
    col1, col2 = st.columns(2)
    col1.download_button("⬇️ Download CSV", history.to_csv(index=False).encode("utf-8-sig"),
                         "rain_history.csv", "text/csv")
    col2.button("🗑️ Clear history", on_click=lambda: st.session_state.pop("history", None))

st.caption("Built with Python, Scikit-learn and Streamlit")

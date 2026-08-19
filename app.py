from __future__ import annotations

import json
import pickle
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import streamlit as st


APP_DIR = Path(__file__).parent
LOG_PATH = APP_DIR / "data" / "water_usage.csv"
PROFILE_PATH = APP_DIR / "data" / "user_profile.json"
MODEL_PATH = APP_DIR / "models" / "water_requirement_model.pkl"

st.set_page_config(
    page_title="Irrigation Management Agent | Water intelligence",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    try:
        with MODEL_PATH.open("rb") as model_file:
            return pickle.load(model_file)
    except Exception:
        return None


def load_logs() -> pd.DataFrame:
    if LOG_PATH.exists():
        return pd.read_csv(LOG_PATH, parse_dates=["date"])
    return pd.DataFrame(
        columns=["date", "zone", "planned_liters", "actual_liters", "duration_minutes", "status"]
    )


def save_logs(logs: pd.DataFrame) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    logs.to_csv(LOG_PATH, index=False)


def load_profile() -> dict[str, object]:
    default_profile = {
        "name": "Avery Morgan",
        "email": "avery@irrigationagent.farm",
        "role": "Farm manager",
        "farm_name": "Verdant Valley Farm",
        "location": "Fresno, California",
        "area": 2400,
        "crop_type": "Mixed vegetables",
        "units": "Metric (L, m²)",
        "alerts": True,
        "weekly_digest": True,
    }
    if PROFILE_PATH.exists():
        try:
            with PROFILE_PATH.open(encoding="utf-8") as profile_file:
                return {**default_profile, **json.load(profile_file)}
        except (OSError, json.JSONDecodeError):
            pass
    return default_profile


def save_profile(profile: dict[str, object]) -> None:
    PROFILE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with PROFILE_PATH.open("w", encoding="utf-8") as profile_file:
        json.dump(profile, profile_file, indent=2)


def fallback_prediction(
    temperature: float,
    humidity: float,
    rainfall: float,
    soil_moisture: float,
    crop_coefficient: float,
    area: float,
) -> float:
    """Estimate daily liters using a compact ET-style water balance."""
    vapor_pressure_deficit = max(0.1, (1 - humidity / 100) * (temperature + 8) / 20)
    reference_et = max(1.2, 0.18 * temperature + 0.9 * vapor_pressure_deficit)
    effective_rain = rainfall * 0.75
    soil_credit = max(0, (soil_moisture - 28) * 0.06)
    net_mm = max(0.4, reference_et * crop_coefficient - effective_rain - soil_credit)
    return round(net_mm * area, 1)


def predict_requirement(inputs: dict[str, float]) -> tuple[float, str]:
    model = load_model()
    if model is not None:
        features = pd.DataFrame([inputs])
        try:
            prediction = float(model.predict(features)[0])
            return max(0.0, round(prediction, 1)), "Trained model"
        except Exception:
            pass
    return fallback_prediction(**inputs), "ET balance fallback"


def build_schedule(
    start_date: date,
    days: int,
    zones: list[dict[str, float | str]],
    rain_chance: float,
) -> pd.DataFrame:
    rows = []
    for day_offset in range(days):
        run_date = start_date + timedelta(days=day_offset)
        for zone in zones:
            rain_adjustment = 0.72 if rain_chance >= 60 else 0.9 if rain_chance >= 35 else 1.0
            liters = round(float(zone["daily_liters"]) * rain_adjustment, 1)
            duration = max(5, round(liters / float(zone["flow_lpm"])))
            rows.append(
                {
                    "date": run_date,
                    "zone": zone["name"],
                    "start": "05:30",
                    "duration": f"{duration} min",
                    "water": f"{liters:,.0f} L",
                    "trigger": "Rain-aware" if rain_adjustment < 1 else "Standard cycle",
                    "status": "Ready",
                }
            )
    return pd.DataFrame(rows)


# --- Styling ---------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
:root { --ink:#f5f1ff; --muted:#aaa2bc; --line:#382b54; --mint:#281d43; --green:#bb8cff; --orange:#ffb86b; --violet:#8d5cf6; --cyan:#70e0da; }
html, body, [class*="css"] { font-family:'DM Sans', sans-serif; color:var(--ink); }
body, .stApp { background:#09070f; }
.stApp { background:radial-gradient(circle at 84% 4%, rgba(112,64,206,.22), transparent 28rem), radial-gradient(circle at 12% 46%, rgba(50,30,105,.18), transparent 34rem), #09070f; }
[data-testid="stAppViewContainer"] { background:transparent; }
[data-testid="stHeader"] { background:rgba(9,7,15,.72); }
h1, h2, h3 { font-family:'Space Grotesk', sans-serif; letter-spacing:0 !important; }
.stCaption, [data-testid="stCaptionContainer"] { color:#aaa2bc !important; }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#120c20 0%,#0d0916 100%); border-right:1px solid #302047; }
[data-testid="stSidebar"] h1 { font-size:1.2rem; color:#f7f2ff; }
[data-testid="stSidebar"] hr { border-color:#382b54; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:#b8aec9; }
.hero { background:linear-gradient(115deg,#160d29 0%,#27134c 58%,#48218c 100%); border:1px solid #5f3aa0; color:white; padding:2rem 2.25rem; border-radius:14px; margin-bottom:1.25rem; position:relative; overflow:hidden; box-shadow:0 18px 55px rgba(34,13,75,.34); }
.hero:after { content:'◌'; position:absolute; right:3%; top:-35%; font-size:19rem; line-height:1; color:rgba(194,157,255,.09); }
.hero h1 { color:white; font-size:2.2rem; margin:0 0 .4rem; position:relative; z-index:1; }
.hero p { color:#d8ccef; margin:0; max-width:620px; position:relative; z-index:1; }
.eyebrow { text-transform:uppercase; color:#c5a5ff; font-weight:700; font-size:.72rem; letter-spacing:.12em; margin-bottom:.65rem; }
.metric { border:1px solid var(--line); border-radius:10px; padding:1rem 1.1rem; background:linear-gradient(145deg,rgba(35,24,57,.95),rgba(18,12,30,.96)); min-height:112px; box-shadow:0 10px 30px rgba(0,0,0,.18); }
.metric-label { color:var(--muted); font-size:.78rem; text-transform:uppercase; letter-spacing:.06em; }
.metric-value { color:var(--ink); font-family:'Space Grotesk'; font-size:1.7rem; font-weight:700; margin:.35rem 0; }
.metric-note { color:var(--cyan); font-size:.75rem; }
.section-title { font-family:'Space Grotesk'; font-size:1.22rem; font-weight:700; margin:1.4rem 0 .8rem; }
.callout { background:rgba(53,29,80,.72); border-left:4px solid var(--orange); padding:.9rem 1rem; border-radius:0 8px 8px 0; color:#eadfff; font-size:.9rem; }
button[kind="primary"], [data-testid="stFormSubmitButton"] button { background:linear-gradient(135deg,#7442db,#9a63ff) !important; border-color:#aa7cff !important; color:#fff !important; box-shadow:0 8px 22px rgba(112,64,206,.25); }
input, textarea, [data-baseweb="select"] > div { background:#151021 !important; color:#f5f1ff !important; border-color:#49346d !important; }
div[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:10px; overflow:hidden; background:#120c1d; }
.profile-card { border:1px solid #49346d; border-radius:12px; padding:1.1rem 1.2rem; background:linear-gradient(145deg,rgba(38,24,63,.92),rgba(17,11,28,.96)); }
.avatar { width:64px; height:64px; border-radius:50%; display:grid; place-items:center; background:linear-gradient(135deg,#9a63ff,#5c2cad); color:white; font-family:'Space Grotesk'; font-size:1.35rem; font-weight:700; box-shadow:0 8px 24px rgba(112,64,206,.35); }
.top-profile { display:flex; align-items:center; justify-content:flex-end; gap:.7rem; margin:0 0 1rem auto; padding:.55rem .7rem .55rem 1rem; width:max-content; border:1px solid #49346d; border-radius:999px; background:rgba(24,14,40,.82); box-shadow:0 8px 24px rgba(0,0,0,.2); position:sticky; top:.75rem; z-index:10; }
.top-profile .avatar { width:38px; height:38px; font-size:.9rem; box-shadow:none; }
.top-profile-copy { text-align:right; line-height:1.15; }
.top-profile-name { color:#fff; font-size:.86rem; font-weight:700; }
.top-profile-role { color:#aaa2bc; font-size:.7rem; margin-top:.2rem; }
.sidebar-profile { display:flex; align-items:center; gap:.65rem; margin:.75rem 0 1rem; padding:.55rem .65rem; border:1px solid #49346d; border-radius:10px; background:rgba(24,14,40,.82); }
.sidebar-profile .avatar { width:34px; height:34px; font-size:.78rem; box-shadow:none; flex:0 0 auto; }
.sidebar-profile-copy { min-width:0; }
.sidebar-profile-name { color:#fff; font-size:.82rem; font-weight:700; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.sidebar-profile-role { color:#aaa2bc; font-size:.68rem; margin-top:.15rem; }
.stRadio label { position:relative; }
.stRadio label:hover::after { position:absolute; left:calc(100% + 12px); top:50%; transform:translateY(-50%); z-index:30; width:190px; padding:.65rem .75rem; border:1px solid #65499a; border-radius:8px; background:#1b102d; color:#eee6ff; box-shadow:0 12px 30px rgba(0,0,0,.42); font-size:.74rem; line-height:1.35; pointer-events:none; white-space:normal; }
.stRadio label:nth-of-type(1):hover::after { content:'See water demand, efficiency, and zone health at a glance.'; }
.stRadio label:nth-of-type(2):hover::after { content:'Predict requirements and generate a rain-aware irrigation schedule.'; }
.stRadio label:nth-of-type(3):hover::after { content:'Record actual water delivery and compare it with the plan.'; }
.stRadio label:nth-of-type(4):hover::after { content:'Update your identity, farm context, and notification preferences.'; }
.profile-name { font-family:'Space Grotesk'; color:#fff; font-size:1.2rem; font-weight:700; margin-top:.75rem; }
.profile-meta { color:#aaa2bc; font-size:.82rem; margin-top:.2rem; }
.profile-stat { border-top:1px solid #382b54; margin-top:1rem; padding-top:.8rem; color:#d9d0e7; font-size:.85rem; }
div[data-testid="stTabs"] button { font-weight:600; }
</style>
""",
    unsafe_allow_html=True,
)

if "logs" not in st.session_state:
    st.session_state.logs = load_logs()
if "profile" not in st.session_state:
    st.session_state.profile = load_profile()

# --- Sidebar ---------------------------------------------------------------
st.sidebar.markdown("# 🌱 Irrigation Management Agent")
st.sidebar.caption("Irrigation intelligence for every growing cycle")
profile = st.session_state.profile
initials = "".join(part[0] for part in str(profile["name"]).split()[:2]).upper()
st.sidebar.markdown(f'<div class="sidebar-profile"><div class="avatar">{initials}</div><div class="sidebar-profile-copy"><div class="sidebar-profile-name">{profile["name"]}</div><div class="sidebar-profile-role">{profile["role"]}</div></div></div>', unsafe_allow_html=True)
view = st.sidebar.radio("Workspace", ["📊 Overview", "🚿 Plan irrigation", "💧 Usage log", "👤 Profile"], label_visibility="collapsed")
if st.sidebar.button("↻ Refresh page", use_container_width=True):
    st.rerun()

if view == "👤 Profile":
    profile = st.session_state.profile
    initials = "".join(part[0] for part in str(profile["name"]).split()[:2]).upper()
    st.markdown('<div class="eyebrow">Account center</div><h1>Your profile</h1>', unsafe_allow_html=True)
    st.caption("Keep your farm context and notification preferences current so the agent can make better decisions.")
    profile_left, profile_right = st.columns([1.35, 1])
    with profile_left:
        with st.form("profile_form"):
            st.markdown('<div class="section-title">Personal details</div>', unsafe_allow_html=True)
            details_a, details_b = st.columns(2)
            with details_a:
                profile_name = st.text_input("Full name", value=str(profile["name"]))
                profile_email = st.text_input("Email", value=str(profile["email"]))
            with details_b:
                roles = ["Farm manager", "Agronomist", "Field operator", "Owner"]
                profile_role = st.selectbox("Role", roles, index=roles.index(str(profile["role"])) if str(profile["role"]) in roles else 0)
                profile_location = st.text_input("Location", value=str(profile["location"]))
            st.markdown('<div class="section-title">Farm context</div>', unsafe_allow_html=True)
            farm_a, farm_b = st.columns(2)
            with farm_a:
                farm_name = st.text_input("Farm name", value=str(profile["farm_name"]))
                farm_area = st.number_input("Managed area (m²)", 1.0, 1000000.0, float(profile["area"]), 100.0)
            with farm_b:
                crop_type = st.text_input("Primary crop type", value=str(profile["crop_type"]))
                units_options = ["Metric (L, m²)", "Imperial (gal, acres)"]
                units = st.selectbox("Measurement units", units_options, index=units_options.index(str(profile["units"])) if str(profile["units"]) in units_options else 0)
            st.markdown('<div class="section-title">Notifications</div>', unsafe_allow_html=True)
            alerts = st.checkbox("Critical irrigation alerts", value=bool(profile["alerts"]))
            weekly_digest = st.checkbox("Weekly water efficiency digest", value=bool(profile["weekly_digest"]))
            profile_saved = st.form_submit_button("Save profile", type="primary", use_container_width=True)
        if profile_saved:
            st.session_state.profile = {"name": profile_name, "email": profile_email, "role": profile_role, "farm_name": farm_name, "location": profile_location, "area": farm_area, "crop_type": crop_type, "units": units, "alerts": alerts, "weekly_digest": weekly_digest}
            save_profile(st.session_state.profile)
            st.success("Profile updated and saved locally.")
    with profile_right:
        st.markdown('<div class="section-title">Operations team</div>', unsafe_allow_html=True)
        team = pd.DataFrame({"Member": ["Jordan Lee", "Priya Shah", "You"], "Role": ["Agronomist", "Field operator", str(profile["role"])], "Status": ["Online", "Away", "Active"]})
        st.dataframe(team, hide_index=True, use_container_width=True)

elif view == "📊 Overview":
    st.markdown(
        '<div class="hero"><div class="eyebrow">Tuesday · 19 August 2026</div><h1>Keep every drop purposeful.</h1><p>One calm command center for predicting demand, shaping schedules, and learning from actual usage.</p></div>',
        unsafe_allow_html=True,
    )
    logs = st.session_state.logs.copy()
    planned = float(logs["planned_liters"].sum()) if not logs.empty else 12480.0
    actual = float(logs["actual_liters"].sum()) if not logs.empty else 10860.0
    efficiency = round(actual / planned * 100) if planned else 0
    cols = st.columns(4)
    metrics = [("Today’s requirement", "8,420 L", "Across 4 active zones"), ("7-day forecast", "54,180 L", "↓ 12% from last week"), ("Water efficiency", f"{efficiency or 87}%", "Target: 85%+"), ("Next cycle", "05:30", "Tomorrow morning")]
    for column, (label, value, note) in zip(cols, metrics):
        column.markdown(f'<div class="metric"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>', unsafe_allow_html=True)

    left, right = st.columns([1.55, 1])
    with left:
        st.markdown('<div class="section-title">Water demand trend</div>', unsafe_allow_html=True)
        trend = pd.DataFrame({"Predicted": [7.9, 8.2, 7.5, 9.1, 8.7, 8.4, 8.1], "Actual": [7.6, 8.0, 7.1, 8.5, 8.3, 7.9, 7.8]}, index=["Wed", "Thu", "Fri", "Sat", "Sun", "Mon", "Tue"])
        st.line_chart(trend, color=["#a875ff", "#70e0da"], height=260)
    with right:
        st.markdown('<div class="section-title">Zone health</div>', unsafe_allow_html=True)
        zone_health = pd.DataFrame({"Zone": ["North field", "Greenhouse", "Orchard", "Nursery"], "Moisture": [38, 61, 31, 47], "Signal": ["Optimal", "High", "Watch", "Optimal"]})
        st.dataframe(zone_health, hide_index=True, use_container_width=True, column_config={"Moisture": st.column_config.ProgressColumn("Soil moisture", min_value=0, max_value=100, format="%d%%")})
        st.markdown('<div class="callout">North field is trending dry. The next schedule has been nudged 8% higher to protect root depth.</div>', unsafe_allow_html=True)

elif view == "🚿 Plan irrigation":
    st.markdown('<div class="eyebrow">Prediction studio</div><h1>Plan the next cycle</h1>', unsafe_allow_html=True)
    st.caption("Adjust field conditions, then let the agent translate them into a practical watering plan.")
    with st.form("prediction_form"):
        st.markdown('<div class="section-title">Field conditions</div>', unsafe_allow_html=True)
        first, second, third = st.columns(3)
        with first:
            area = st.number_input("Area (m²)", 100.0, 100000.0, 2400.0, 100.0)
            temperature = st.slider("Temperature (°C)", 5.0, 45.0, 29.0, .5)
        with second:
            humidity = st.slider("Relative humidity (%)", 10, 100, 54)
            rainfall = st.number_input("Rainfall forecast (mm)", 0.0, 100.0, 3.0, .5)
        with third:
            soil_moisture = st.slider("Soil moisture (%)", 0, 100, 34)
            crop_coefficient = st.slider("Crop coefficient", .30, 1.40, .85, .05)
        st.markdown('<div class="section-title">Schedule settings</div>', unsafe_allow_html=True)
        settings_a, settings_b, settings_c = st.columns(3)
        with settings_a:
            start_date = st.date_input("Start date", date.today())
        with settings_b:
            schedule_days = st.selectbox("Planning horizon", [3, 5, 7, 14], index=2, format_func=lambda value: f"{value} days")
        with settings_c:
            rain_chance = st.slider("Rain probability (%)", 0, 100, 30)
        submitted = st.form_submit_button("Generate irrigation plan", type="primary", use_container_width=True)

    if submitted or "prediction" not in st.session_state:
        inputs = {"temperature": temperature, "humidity": humidity, "rainfall": rainfall, "soil_moisture": soil_moisture, "crop_coefficient": crop_coefficient, "area": area}
        daily_liters, engine = predict_requirement(inputs)
        st.session_state.prediction = (daily_liters, engine, inputs, start_date, schedule_days, rain_chance)

    if "prediction" in st.session_state:
        daily_liters, engine, inputs, start_date, schedule_days, rain_chance = st.session_state.prediction
        st.divider()
        result_col, detail_col = st.columns([1, 1.4])
        with result_col:
            st.markdown('<div class="metric"><div class="metric-label">Predicted daily requirement</div><div class="metric-value">{:,.0f} L</div><div class="metric-note">{} · confidence: operational</div></div>'.format(daily_liters, engine), unsafe_allow_html=True)
        with detail_col:
            st.info(f"The agent will distribute {daily_liters * schedule_days:,.0f} L over {schedule_days} days. Rain-aware reduction is {'active' if rain_chance >= 35 else 'standby'}.")
        zones = [{"name": "North field", "daily_liters": daily_liters * .38, "flow_lpm": 72}, {"name": "Greenhouse", "daily_liters": daily_liters * .22, "flow_lpm": 38}, {"name": "Orchard", "daily_liters": daily_liters * .28, "flow_lpm": 55}, {"name": "Nursery", "daily_liters": daily_liters * .12, "flow_lpm": 28}]
        schedule = build_schedule(start_date, schedule_days, zones, rain_chance)
        st.markdown('<div class="section-title">Recommended schedule</div>', unsafe_allow_html=True)
        st.dataframe(schedule, hide_index=True, use_container_width=True)
        csv = schedule.to_csv(index=False).encode("utf-8")
        st.download_button("Download schedule CSV", csv, "irrigation_schedule.csv", "text/csv")

else:
    st.markdown('<div class="eyebrow">Field journal</div><h1>Water usage log</h1>', unsafe_allow_html=True)
    st.caption("Record actual delivery against the plan so the agent can improve its next prediction.")
    with st.form("usage_form", clear_on_submit=True):
        log_cols = st.columns(5)
        with log_cols[0]:
            log_date = st.date_input("Date", date.today())
        with log_cols[1]:
            log_zone = st.selectbox("Zone", ["North field", "Greenhouse", "Orchard", "Nursery"])
        with log_cols[2]:
            planned_liters = st.number_input("Planned liters", 0.0, 100000.0, 2100.0, 50.0)
        with log_cols[3]:
            actual_liters = st.number_input("Actual liters", 0.0, 100000.0, 1980.0, 50.0)
        with log_cols[4]:
            duration = st.number_input("Runtime (min)", 0, 1440, 30, 5)
        log_submitted = st.form_submit_button("Add usage record", type="primary", use_container_width=True)
    if log_submitted:
        new_row = pd.DataFrame([{"date": log_date, "zone": log_zone, "planned_liters": planned_liters, "actual_liters": actual_liters, "duration_minutes": duration, "status": "Logged"}])
        st.session_state.logs = pd.concat([st.session_state.logs, new_row], ignore_index=True)
        save_logs(st.session_state.logs)
        st.success("Usage record saved.")
    logs = st.session_state.logs.copy()
    if logs.empty:
        st.info("No field records yet. Add the first run above.")
    else:
        logs["variance"] = logs["actual_liters"] - logs["planned_liters"]
        st.dataframe(logs.sort_values("date", ascending=False), hide_index=True, use_container_width=True)
        st.download_button("Export usage log", logs.to_csv(index=False).encode("utf-8"), "water_usage.csv", "text/csv")

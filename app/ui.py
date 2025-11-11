import os
from datetime import datetime, timezone
import requests
import pandas as pd
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="CBH", layout="wide")
st.title("Прогноз высоты нижней границы облачности (CBH)")

def call_api(icao: str, run_time: datetime, leads: list[int]) -> dict:
    payload = {"icao": icao.upper(),
               "run_time": run_time.astimezone(timezone.utc).isoformat(),
               "lead_hours": leads}
    try:
        r = requests.post(f"{API_URL}/predict", json=payload, timeout=30)
        if r.status_code != 200:
            return {"error": f"API {r.status_code}: {r.text}"}
        return r.json()
    except Exception as e:
        return {"error": str(e)}

def ping_health() -> str:
    try:
        r = requests.get(f"{API_URL}/health", timeout=5)
        ok = (r.status_code == 200)
        return "ok" if ok else f"bad({r.status_code})"
    except Exception as e:
        return f"down({e.__class__.__name__})"

with st.sidebar:
    st.caption(f"API: {API_URL} • health: {ping_health()}")
    now_utc = datetime.now(timezone.utc)
    icao = st.text_input("ICAO", value="ULLI").upper()
    d = st.date_input("Дата запуска (UTC)", value=now_utc.date())
    t = st.time_input("Время запуска (UTC)", value=now_utc.time().replace(microsecond=0))
    leads = st.multiselect("Сроки, ч", options=[0,1,3,6,12,24], default=[0,3,6,12,24])
    if st.button("Обновить", type="primary"):
        run_time = datetime.combine(d, t).replace(tzinfo=timezone.utc)
        st.session_state["pred"] = call_api(icao, run_time, leads)

pred = st.session_state.get("pred")
if not pred:
    st.info("Задайте параметры слева и нажмите «Обновить».")
elif "error" in pred:
    st.error(pred["error"])
else:
    st.subheader(f"{pred.get('icao','?')} — {pred.get('run_time','?')}")
    items = pred.get("items", [])
    if not items:
        st.warning("Пустой ответ от API.")
    else:
        df = pd.DataFrame(items)
        st.dataframe(df, use_container_width=True)
        need = {"lead_h","cbh_q10","cbh_q50","cbh_q90"}
        if need.issubset(df.columns):
            st.line_chart(df.set_index("lead_h")[["cbh_q10","cbh_q50","cbh_q90"]])

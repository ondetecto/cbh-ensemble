from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
from datetime import datetime
import pandas as pd
from pathlib import Path
from .config import DATA_DIR
from .baselines import cbh_from_t_td

app = FastAPI(title="CBH Forecast API")

class PredictReq(BaseModel):
    icao: str
    run_time: datetime
    lead_hours: List[int]

@app.get("/health")
def health():
    return {"status": "ok"}

def load_obs(icao:str) -> pd.DataFrame:
    p = DATA_DIR/"metar"/f"{icao.upper()}.parquet"
    if not p.exists():
        raise HTTPException(status_code=404, detail=f"No metar file: {p}")
    df = pd.read_parquet(p)
    # нормализуем время
    df["time"] = pd.to_datetime(df["time"], utc=True)
    return df.sort_values("time")

@app.post("/predict")
def predict(req: PredictReq):
    icao = req.icao.upper()
    df = load_obs(icao)
    # берём последнее наблюдение <= run_time
    t0 = pd.to_datetime(req.run_time).tz_convert("UTC") if pd.to_datetime(req.run_time).tzinfo else pd.to_datetime(req.run_time).tz_localize("UTC")
    df0 = df[df["time"] <= t0]
    if df0.empty:
        raise HTTPException(status_code=400, detail="No observations before run_time")
    last = df0.iloc[-1]

    # базовый CBH по T−Td
    cbh_tt = float(cbh_from_t_td(pd.Series([last["t_c"]]), pd.Series([last["td_c"]])).iloc[0])

    items = []
    for h in req.lead_hours:
        # простая стойкость CBH + безопасный интервал
        q50 = max(cbh_tt, 0.0)
        q10 = max(0.6 * q50, 0.0)
        q90 = 1.6 * q50
        p_lt_150 = 1.0 if q50 < 150 else 0.2 if q10 < 150 else 0.0
        p_lt_300 = 1.0 if q50 < 300 else 0.5 if q10 < 300 else 0.1
        clas = "LIFR" if q50 < 150 else "IFR" if q50 < 300 else "MVFR" if q50 < 900 else "VFR"
        items.append({
            "lead_h": h,
            "cbh_q10": round(q10,1),
            "cbh_q50": round(q50,1),
            "cbh_q90": round(q90,1),
            "p_lt_150": round(p_lt_150,2),
            "p_lt_300": round(p_lt_300,2),
            "class": clas
        })
    return {"icao": icao, "run_time": t0.isoformat(), "items": items}

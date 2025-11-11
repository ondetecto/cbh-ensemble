from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Tuple, Optional
from datetime import datetime, timezone
import pandas as pd
import json, math, os

from config import DATA_DIR, MODELS_DIR

app = FastAPI(title="CBH Forecast API")

# --------- схемы ---------
class PredictReq(BaseModel):
    icao: str
    run_time: datetime          # UTC или локальное время
    lead_hours: List[int]       # например [0,1,3,6,12,24]

# --------- утилиты ---------
def to_utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)

def load_obs(icao: str) -> pd.DataFrame:
    p = DATA_DIR / "metar" / f"{icao.upper()}.parquet"
    if not p.exists():
        raise HTTPException(status_code=404, detail=f"Missing file {p}")
    df = pd.read_parquet(p)
    df["time"] = pd.to_datetime(df["time"], utc=True, errors="coerce")
    df = df.dropna(subset=["time"]).sort_values("time")
    need = {"t_c", "td_c", "cbh_m"}
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise HTTPException(status_code=400, detail=f"Columns absent: {miss}")
    return df

def _snap_run_time(df: pd.DataFrame, t0: datetime) -> datetime:
    """Если run_time вне диапазона наблюдений, подставляет ближайшее доступное время."""
    t0u = pd.to_datetime(t0, utc=True)
    tmin, tmax = df["time"].min(), df["time"].max()
    if t0u < tmin:
        return tmin.to_pydatetime()
    if t0u > tmax:
        return tmax.to_pydatetime()
    return t0u.to_pydatetime()

def load_k(icao: str) -> float:
    p = MODELS_DIR / f"cbh_k_{icao}.json"
    if p.exists():
        try:
            return float(json.loads(p.read_text())["k"])
        except Exception:
            pass
    return 125.0  # дефолт CBH ≈ k·(T−Td)

def load_blend(icao: str) -> Tuple[float, float]:
    p = MODELS_DIR / f"cbh_blend_{icao}.json"
    if p.exists():
        try:
            jb = json.loads(p.read_text())
            return float(jb.get("w", 0.0)), float(jb.get("h0", 6.0))
        except Exception:
            pass
    return 0.0, 6.0  # по умолчанию без смешивания

def try_cbh_from_gc(icao: str, run_time_utc: pd.Timestamp) -> Optional[float]:
    """Ленивый импорт GC/ERA5. Выключено, если GC_ENABLED != '1'."""
    if os.getenv("GC_ENABLED", "0") != "1":
        return None
    try:
        from data_io import load_graphcast
        from features import features_from_ds
        # Путь к локальному Zarr (замени под свой набор)
        zpath = DATA_DIR / "gc/2025/10/graphcast_2025100100.zarr"
        if not zpath.exists():
            return None
        ds = load_graphcast(zpath.as_posix())
        X = features_from_ds(ds, icao, pd.to_datetime(run_time_utc))
        t2m = float(X.iloc[0]["t2m_c"])
        td2 = float(X.iloc[0]["td2m_c"])
        cbh_gc = 125.0 * max(t2m - td2, 0.0)
        return max(cbh_gc, 0.0)
    except Exception:
        return None

# --------- эндпоинты ---------
@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(req: PredictReq):
    icao = req.icao.upper()
    df = load_obs(icao)

    # подправляем время запуска под окно наблюдений
    t0 = _snap_run_time(df, to_utc(req.run_time))
    df0 = df[df["time"] <= t0]
    if df0.empty:
        raise HTTPException(status_code=400, detail="No observations before snapped run_time")
    last = df0.iloc[-1]

    # базис: k·(T−Td) + persistence с экспоненциальным затуханием
    k = load_k(icao)
    w0, h0 = load_blend(icao)
    base_tt = max(k * max(float(last["t_c"]) - float(last["td_c"]), 0.0), 0.0)
    pers = float(last["cbh_m"]) if pd.notna(last.get("cbh_m", float("nan"))) else base_tt

    # компонент из GC/ERA5 (может быть None)
    cbh_gc = try_cbh_from_gc(icao, pd.to_datetime(t0))

    items = []
    for h in req.lead_hours:
        w = w0 * math.exp(-float(h) / max(h0, 1e-6))  # затухание persistence с горизонтом
        q50 = (1.0 - w) * base_tt + w * pers

        if cbh_gc is not None:
            q50 = 0.5 * q50 + 0.5 * cbh_gc  # мягкое смешивание

        q10 = max(0.6 * q50, 0.0)
        q90 = 1.6 * q50
        p_lt_150 = 1.0 if q50 < 150 else (0.2 if q10 < 150 else 0.0)
        p_lt_300 = 1.0 if q50 < 300 else (0.5 if q10 < 300 else 0.1)
        cls = "LIFR" if q50 < 150 else "IFR" if q50 < 300 else "MVFR" if q50 < 900 else "VFR"

        items.append({
            "lead_h": int(h),
            "cbh_q10": round(q10, 1),
            "cbh_q50": round(q50, 1),
            "cbh_q90": round(q90, 1),
            "p_lt_150": round(p_lt_150, 2),
            "p_lt_300": round(p_lt_300, 2),
            "class": cls
        })

    return {
        "icao": icao,
        "run_time": t0.isoformat(),
        "items": items
    }

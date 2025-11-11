from pathlib import Path
from typing import Optional
import pandas as pd
import xarray as xr

from config import DATA_DIR

# ---------- METAR / Ceilometer ----------

def load_metar_parquet(icao: str) -> pd.DataFrame:
    """
    /data/metar/<ICAO>.parquet -> DataFrame с колонками:
    time(UTC), icao, cbh_m, vis_m, t_c, td_c, p_hpa, wind10m_ms
    """
    p = (DATA_DIR / "metar" / f"{icao.upper()}.parquet")
    if not p.exists():
        raise FileNotFoundError(f"no metar file: {p}")
    df = pd.read_parquet(p)
    df["time"] = pd.to_datetime(df["time"], utc=True, errors="coerce")
    return df.sort_values("time")


# ---------- GraphCast / ERA5 in Zarr ----------

def load_graphcast(path: str | Path) -> xr.Dataset:
    """
    Открыть локальный/облачный Zarr (consolidated если есть).
    """
    path = str(path)
    try:
        return xr.open_zarr(path, consolidated=True)
    except Exception:
        return xr.open_zarr(path, consolidated=False)


def gc_path_for(run_time_utc: pd.Timestamp) -> Path:
    """
    Стандартный путь для локального Zarr:
    /data/gc/YYYY/MM/graphcast_YYYYMMDDHH.zarr
    """
    rt = pd.to_datetime(run_time_utc).tz_convert("UTC")
    y = rt.strftime("%Y")
    m = rt.strftime("%m")
    tag = rt.strftime("%Y%m%d%H")
    return DATA_DIR / "gc" / y / m / f"graphcast_{tag}.zarr"


def try_open_gc_for_time(run_time_utc: pd.Timestamp) -> Optional[xr.Dataset]:
    """
    Попытаться открыть точный файл по времени. Если точного нет,
    вернём None.
    """
    p = gc_path_for(run_time_utc)
    if p.exists():
        return load_graphcast(p)
    return None

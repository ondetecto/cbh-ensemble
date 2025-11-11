import pandas as pd
from pathlib import Path
from typing import Dict, Any
import xarray as xr
import math

from config import CONFIG_DIR

# Набор признаков, которые формируем из Zarr
FEATURES = [
    "t2m_c",      # температура 2 м, °C
    "td2m_c",     # точка росы 2 м, °C
    "u10",        # ветер U, м/с
    "v10",        # ветер V, м/с
    "psl_hpa",    # давление у поверхности, гПа
    "hour",       # час запуска
    "month",      # месяц
    "elev_m",     # высота площадки, м
]

# ------------ утилиты --------------

def _parse_sites_yaml(path: Path) -> Dict[str, Dict[str, Any]]:
    """
    Минимальный парсер под формат:
    sites:
      - icao: ULLI
        name: Pulkovo
        lat: 59.8003
        lon: 30.2625
        elev_m: 24
        gc_radius_km: 40
    Без внешних зависимостей.
    """
    text = path.read_text(encoding="utf-8")
    sites = {}
    cur = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("- "):  # новая запись
            if cur:
                icao = cur.get("icao", "").upper()
                if icao:
                    sites[icao] = cur
            cur = {}
            # возможен "- icao: ULLI"
            if "icao:" in line:
                cur["icao"] = line.split("icao:", 1)[1].strip()
            continue
        if ":" in line and cur is not None:
            k, v = line.split(":", 1)
            k = k.strip()
            v = v.strip()
            # числа
            if k in {"lat", "lon", "elev_m", "gc_radius_km"}:
                try:
                    cur[k] = float(v)
                except ValueError:
                    cur[k] = v
            else:
                cur[k] = v
    if cur:
        icao = cur.get("icao", "").upper()
        if icao:
            sites[icao] = cur
    return sites

def _site_meta(icao: str) -> Dict[str, Any]:
    sites = _parse_sites_yaml(CONFIG_DIR / "sites.yaml")
    icao = icao.upper()
    if icao not in sites:
        raise KeyError(f"ICAO {icao} not found in sites.yaml")
    s = sites[icao]
    # приведение типов
    s["lat"] = float(s.get("lat"))
    s["lon"] = float(s.get("lon"))
    s["elev_m"] = float(s.get("elev_m", 0.0))
    return s

def _coord_names(ds: xr.Dataset) -> tuple[str, str]:
    """Определить имена координат широты и долготы."""
    cand_lat = [c for c in ("latitude", "lat", "y") if c in ds.coords]
    cand_lon = [c for c in ("longitude", "lon", "x") if c in ds.coords]
    if not cand_lat or not cand_lon:
        raise ValueError("Cannot find latitude/longitude coordinates in dataset")
    return cand_lat[0], cand_lon[0]

def _normalize_lon(lon_value: float, ds_lon: xr.DataArray) -> float:
    """Привести долготу к диапазону данных в наборе."""
    lon = float(lon_value)
    ds_min = float(ds_lon.min())
    ds_max = float(ds_lon.max())
    # если долготы в [0,360) и у нас отрицательная — переведём
    if ds_max > 180 and lon < 0:
        lon = lon % 360.0
    # если долготы в [-180,180] и у нас >180 — вернём в этот диапазон
    if ds_min < -180 and lon > 180:
        lon = ((lon + 180) % 360) - 180
    return lon

# ------------ основная функция --------------

def features_from_ds(ds: xr.Dataset, icao: str, run_time) -> pd.DataFrame:
    """
    Извлечь признаки для площадки ICAO и времени run_time из Dataset:
    ожидаемые переменные: t2m, d2m, u10, v10, sp.
    t2m/d2m в Кельвинах, sp в Паскалях.
    """
    s = _site_meta(icao)
    lat_name, lon_name = _coord_names(ds)

    # время: берём ближайший шаг
    ts = pd.to_datetime(run_time)
    ds_t = ds.sel(time=ts, method="nearest") if "time" in ds.coords else ds

    # координаты: ближайшая точка сетки
    lon_target = _normalize_lon(s["lon"], ds.coords[lon_name])
    pt = ds_t.sel({lat_name: s["lat"], lon_name: lon_target}, method="nearest")

    # имена переменных могут немного различаться — проверим алиасы
    def _pick(name: str, aliases: list[str]):
        for nm in [name] + aliases:
            if nm in pt:
                return pt[nm]
        raise KeyError(f"Variable '{name}' not found. Tried aliases: {aliases}")

    t2m = _pick("t2m", ["2m_temperature"])
    d2m = _pick("d2m", ["2m_dewpoint_temperature"])
    u10 = _pick("u10", ["10m_u_component_of_wind"])
    v10 = _pick("v10", ["10m_v_component_of_wind"])
    sp  = _pick("sp",  ["surface_pressure", "mean_sea_level_pressure"])

    # конверсии единиц
    t2m_c = float(t2m.values) - 273.15
    td2m_c = float(d2m.values) - 273.15
    u10_v = float(u10.values)
    v10_v = float(v10.values)
    psl_hpa = float(sp.values) / 100.0  # Па -> гПа

    row = {
        "t2m_c": t2m_c,
        "td2m_c": td2m_c,
        "u10": u10_v,
        "v10": v10_v,
        "psl_hpa": psl_hpa,
        "hour": ts.hour,
        "month": ts.month,
        "elev_m": s["elev_m"],
    }
    # вернуть строго в порядке FEATURES
    return pd.DataFrame([[row[k] for k in FEATURES]], columns=FEATURES)

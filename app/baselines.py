import numpy as np
import pandas as pd

def cbh_from_t_td(t_c: pd.Series, td_c: pd.Series) -> pd.Series:
    return 125.0 * (t_c - td_c).clip(lower=0)

def persistence(series: pd.Series, lead_steps: int) -> pd.Series:
    return pd.Series(np.repeat(series.iloc[-1], lead_steps))

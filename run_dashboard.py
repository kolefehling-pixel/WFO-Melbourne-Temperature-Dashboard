# ==========================================
# WFO MELBOURNE TEMPERATURE DASHBOARD — DATA ENGINE
# GitHub Actions / local headless execution
# ==========================================

import os
import io
import time
import datetime
import calendar
import requests
import pandas as pd
import numpy as np
import urllib3
import concurrent.futures
from pathlib import Path
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import xml.etree.ElementTree as ET
import warnings

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
CACHE_DIR = Path(os.environ.get("WEATHER_CACHE_DIR", BASE_DIR / "Weather_Data_Cache"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)
(DATA_DIR / "observed_heatrisk").mkdir(parents=True, exist_ok=True)

print("1. Starting WFO Melbourne data engine in headless mode...")

warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option('future.no_silent_downcasting', True)

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

print("✅ GitHub Actions/local headless mode active. Starting data engine...\n")

session = requests.Session()
retries = Retry(total=5, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
session.mount('https://', HTTPAdapter(max_retries=retries, pool_connections=50, pool_maxsize=50))

OVERLAP_DAYS = 0
RECENT_DAYS = 5
# CACHE BUSTER: Bumped to v7 to clear the corrupted 11/04 Extreme HeatRisk data
CACHE_VERSION = "incremental_v7"
TODAY_LOCAL = pd.Timestamp.now("America/New_York").normalize().tz_localize(None)
FAST_CUTOFF = TODAY_LOCAL - pd.Timedelta(days=RECENT_DAYS)

def _read_pickle(path, columns=None):
    if os.path.exists(path):
        try: return pd.read_pickle(path)
        except: pass
    return pd.DataFrame(columns=columns or [])

def _save_pickle(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    pd.to_pickle(obj, tmp)
    os.replace(tmp, path)

def _merge_date_cache(old, new, date_col="Date"):
    frames = [x for x in (old, new) if x is not None and not x.empty]
    if not frames: return pd.DataFrame(columns=list(old.columns) if old is not None else [])
    out = pd.concat(frames, ignore_index=True, sort=False)
    out[date_col] = pd.to_datetime(out[date_col], errors="coerce").dt.tz_localize(None).dt.normalize()
    return out.dropna(subset=[date_col]).drop_duplicates(subset=[date_col], keep="last").sort_values(date_col).reset_index(drop=True)

ACIS_MEM = {}

def incremental_acis_daily(sid, cfg, cache_suffix="acis_daily"):
    memory_key = f"{sid}_{cache_suffix}"
    if memory_key in ACIS_MEM: return ACIS_MEM[memory_key].copy()
    cache_path = os.path.join(CACHE_DIR, f"{sid}_{cache_suffix}_{CACHE_VERSION}.pkl")
    old = _read_pickle(cache_path, ["Date", "Official_Max_Temp", "Official_Min_Temp"])
    today = pd.Timestamp.now("America/New_York").date()
    if old.empty:
        start_text = "por"
    else:
        old["Date"] = pd.to_datetime(old["Date"], errors="coerce").dt.tz_localize(None).dt.normalize()
        latest = old["Date"].max()
        start = max(datetime.date(1900, 1, 1), (latest - pd.Timedelta(days=max(OVERLAP_DAYS, RECENT_DAYS))).date())
        start_text = start.isoformat()
    raw_sid = cfg.get("ghcn") or (sid[1:] if sid.startswith("K") else sid)
    payload = {"sid": raw_sid, "sdate": start_text, "edate": today.isoformat(), "elems": [{"name": "maxt", "units": "F"}, {"name": "mint", "units": "F"}]}
    try:
        resp = session.post("https://data.rcc-acis.org/StnData", json=payload, timeout=45)
        fresh = pd.DataFrame(resp.json().get("data", []), columns=["Date", "Official_Max_Temp", "Official_Min_Temp"]).replace(["M", "T", "S"], np.nan)
        fresh["Date"] = pd.to_datetime(fresh["Date"], errors="coerce")
        for c in ["Official_Max_Temp", "Official_Min_Temp"]: fresh[c] = pd.to_numeric(fresh[c], errors="coerce")
        old = _merge_date_cache(old, fresh)
        _save_pickle(old, cache_path)
    except: pass
    ACIS_MEM[memory_key] = old.copy()
    return old

def incremental_yearly_cache(cache_name, fetch_year_func, start_year, end_year, date_col="Date", refresh_end_year=True):
    cache_path = os.path.join(CACHE_DIR, cache_name)
    cached = _read_pickle(cache_path)
    cached_years = set(pd.to_datetime(cached[date_col], errors="coerce").dropna().dt.year.unique()) if not cached.empty and date_col in cached else set()

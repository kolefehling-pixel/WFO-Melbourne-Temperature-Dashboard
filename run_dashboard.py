# ==========================================
# WFO MELBOURNE TEMPERATURE DASHBOARD (HEADLESS / COLAB)
# ==========================================

import os
import subprocess
import sys
import importlib.util

print("1. Detecting environment and preparing packages...")

try:
    from google.colab import drive, auth
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

if IN_COLAB:
    try:
        drive.mount('/content/drive')
        CACHE_DIR = '/content/drive/MyDrive/Weather_Data_Cache'
        print("=> Google Drive mounted! High-speed caching enabled.")
    except Exception:
        CACHE_DIR = './Weather_Data_Cache'
        print("=> Running locally. Cache will clear after session ends.")
else:
    CACHE_DIR = './Weather_Data_Cache'
    print("=> Running outside Colab (e.g., GitHub Actions). Using local cache directory.")

OUTPUT_DIR = './outputs'
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

_required_modules = {
    "pyarrow": "pyarrow",
    "rasterio": "rasterio",
    "pyproj": "pyproj",
    "shapely": "shapely",
}
if IN_COLAB:
    _required_modules["gspread"] = "gspread"
    _required_modules["google.auth"] = "google-auth"

_missing_packages = []
for _module, _package in _required_modules.items():
    try:
        if importlib.util.find_spec(_module) is None:
            _missing_packages.append(_package)
    except ModuleNotFoundError:
        _missing_packages.append(_package)

if _missing_packages:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *_missing_packages])

import requests, io, time, datetime, calendar
import pandas as pd
import numpy as np
import urllib3
import concurrent.futures
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import xml.etree.ElementTree as ET
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option('future.no_silent_downcasting', True)

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

gc_sheets = None
if IN_COLAB:
    import gspread
    from google.auth import default
    auth.authenticate_user()
    creds, _ = default()
    gc_sheets = gspread.authorize(creds)
    print("✅ Colab Authentication Successful! Starting Accelerated Data Engine...\n")
else:
    print("✅ Headless mode active (skipping Google Sheets auth). Starting Accelerated Data Engine...\n")

session = requests.Session()
retries = Retry(total=5, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
session.mount('https://', HTTPAdapter(max_retries=retries, pool_connections=50, pool_maxsize=50))

OVERLAP_DAYS = 0
RECENT_DAYS = 5
# ⚡ CACHE BUSTER: Bumped to v7 to clear the corrupted 11/04 Extreme HeatRisk data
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
    pieces = [cached] if not cached.empty else []
    for year in range(start_year, end_year + 1):
        if year in cached_years and (year < end_year or not refresh_end_year): continue
        fresh = fetch_year_func(year)
        if fresh is not None and not fresh.empty: pieces.append(fresh)
    if pieces:
        out = pd.concat(pieces, ignore_index=True, sort=False)
        out[date_col] = pd.to_datetime(out[date_col], errors="coerce").dt.tz_localize(None).dt.normalize()
        out = out.dropna(subset=[date_col]).drop_duplicates(subset=[date_col], keep="last").sort_values(date_col)
        _save_pickle(out, cache_path)
        return out.reset_index(drop=True)
    return cached

def cached_historical_run(cache_filename, func, *args, **kwargs):
    cache_path = os.path.join(CACHE_DIR, cache_filename)
    if os.path.exists(cache_path): return pd.read_pickle(cache_path)
    df = func(*args, **kwargs)
    if df is not None and not df.empty: _save_pickle(df, cache_path)
    return df if df is not None else pd.DataFrame()

def stepwise_round(vals): return np.round(np.round(np.round(np.array(vals, dtype=float), 2), 1), 0)
def get_relative_humidity(temp_c, dew_c): return (6.112 * np.exp((17.67 * dew_c) / (dew_c + 243.5))) / (6.112 * np.exp((17.67 * temp_c) / (temp_c + 243.5))) * 100

def calculate_nws_heat_index(T, RH):
    HI = -42.379 + 2.04901523*T + 10.14333127*RH - 0.22475541*T*RH - 0.00683783*T**2 - 0.05481717*RH**2 + 0.00122874*(T**2)*RH + 0.00085282*T*(RH**2) - 0.00000199*(T**2)*(RH**2)
    adj_factor = np.maximum(0, (17 - np.abs(T - 95)) / 17)
    adj1 = np.where((RH < 13) & (T >= 80) & (T <= 112), HI - (((13 - RH) / 4) * np.sqrt(adj_factor)), HI)
    return np.where(T < 80, T, np.where((RH > 85) & (T >= 80) & (T <= 87), adj1 + (((RH - 85) / 10) * ((87 - T) / 5)), adj1))

def calculate_nws_wind_chill(T, V_kts):
    V_mph = V_kts * 1.15078
    WCI = 35.74 + (0.6215 * T) - (35.75 * (V_mph**0.16)) + (0.4275 * T * (V_mph**0.16))
    return np.where((T <= 50) & (V_mph > 3.0), WCI, T)

def calculate_stull_wet_bulb_f(temp_f, rh):
    T = (temp_f - 32) * 5.0 / 9.0
    Tw_c = T * np.arctan(0.151977 * np.sqrt(rh + 8.313659)) + np.arctan(T + rh) - np.arctan(rh - 1.676331) + 0.00391838 * (rh**(1.5)) * np.arctan(0.023101 * rh) - 4.686035
    return (Tw_c * 9.0 / 5.0) + 32

def calculate_liljegren_wbgt_vectorized(df, lat, lon):
    temp_c, dew_c = (df['temp_f'] - 32) * 5.0 / 9.0, (df['dew_f'] - 32) * 5.0 / 9.0
    wind_ms = np.maximum(pd.to_numeric(df['wind_kts'], errors='coerce').fillna(2.0) * 0.514444, 0.5)
    solar_frac = df['skyc1'].map({'CLR': 1.0, 'SKC': 1.0, 'FEW': 0.85, 'SCT': 0.65, 'BKN': 0.35, 'OVC': 0.15, 'VV': 0.05}).fillna(0.75)
    hr = df.index.hour
    solar_irr = np.where((hr >= 7) & (hr <= 19), 1000 * np.sin(np.pi * (hr - 6) / 14) * solar_frac, 0)
    globe_c = temp_c + (solar_irr * 0.015) / np.sqrt(wind_ms)
    nwb_c = temp_c - ((6.112 * np.exp((17.67 * temp_c) / (temp_c + 243.5)) - 6.112 * np.exp((17.67 * dew_c) / (dew_c + 243.5))) * 0.5) / np.sqrt(wind_ms) + (solar_irr * 0.002)
    return (((0.7 * nwb_c) + (0.2 * globe_c) + (0.1 * temp_c)) * 9.0 / 5.0) + 32

def fetch_iem_hi_wc_extremes(stations_dict, start_year=1952, end_year=2026, min_samples=5):
    all_hi, all_wc = [], []
    total_years = end_year - start_year + 1
    ref_df = pd.DataFrame({'MM-DD': pd.date_range(start='2024-01-01', end='2024-12-31').strftime('%m-%d')})
    for sid, cfg in stations_dict.items():
        if not sid.startswith('K'): continue
        raw_sid = sid[1:]
        cache_file = os.path.join(CACHE_DIR, f"{sid}_iem_extremes_v5.pkl")
        if os.path.exists(cache_file):
            df = pd.read_pickle(cache_file)
            try:
                df['Date/Time (Eastern)'] = pd.to_datetime(df['Date/Time (Eastern)'], errors='coerce')
                latest = df['Date/Time (Eastern)'].max()
                if pd.notna(latest):
                    refresh_start = max(pd.Timestamp(start_year, 1, 1), latest - pd.Timedelta(days=max(OVERLAP_DAYS, RECENT_DAYS)))
                    refresh_end = pd.Timestamp.now('America/New_York').tz_localize(None)
                    url = f"https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?station={raw_sid}&data=tmpf&data=dwpf&data=relh&data=sknt&year1={refresh_start.year}&month1={refresh_start.month}&day1={refresh_start.day}&year2={refresh_end.year}&month2={refresh_end.month}&day2={refresh_end.day}&tz=America/New_York&format=onlycomma"
                    response = session.get(url, timeout=45)
                    if response.status_code == 200 and response.text.strip():
                        fresh = pd.read_csv(io.StringIO(response.text), parse_dates=['valid']).replace('M', np.nan).rename(columns={'valid':'Date/Time (Eastern)','tmpf':'temp_f','dwpf':'dew_f','relh':'RH','sknt':'wind_kts'})
                        for col in ['temp_f','dew_f','RH','wind_kts']: fresh[col] = pd.to_numeric(fresh[col], errors='coerce')
                        fresh['Date/Time (Eastern)'] = pd.to_datetime(fresh['Date/Time (Eastern)'], errors='coerce')
                        df = pd.concat([df, fresh], ignore_index=True).dropna(subset=['Date/Time (Eastern)']).drop_duplicates('Date/Time (Eastern)', keep='last').sort_values('Date/Time (Eastern)')
                        _save_pickle(df, cache_file)
            except: pass
        else:
            chunks = []
            def fetch_yr(yr):
                try:
                    r = session.get(f"https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?station={raw_sid}&data=tmpf&data=dwpf&data=relh&data=sknt&year1={yr}&month1=1&day1=1&year2={yr+9}&month2=12&day2=31&tz=America/New_York&format=onlycomma", timeout=40)
                    if r.status_code == 200:
                        c = pd.read_csv(io.StringIO(r.text), parse_dates=['valid'], engine='pyarrow')
                        if not c.empty: return c
                except: pass
                return pd.DataFrame()
            with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
                for future in concurrent.futures.as_completed([executor.submit(fetch_yr, yr) for yr in range(start_year, end_year + 1, 10)]):
                    if not future.result().empty: chunks.append(future.result())
            if not chunks: continue
            df = pd.concat(chunks).replace('M', np.nan).rename(columns={'valid': 'Date/Time (Eastern)', 'tmpf': 'temp_f', 'dwpf': 'dew_f', 'relh': 'RH', 'sknt': 'wind_kts'})
            df[['temp_f', 'dew_f', 'RH', 'wind_kts']] = df[['temp_f', 'dew_f', 'RH', 'wind_kts']].apply(pd.to_numeric, errors='coerce')
            df['Date/Time (Eastern)'] = pd.to_datetime(df['Date/Time (Eastern)'], errors='coerce')
            df = df.dropna(subset=['Date/Time (Eastern)']).drop_duplicates(subset=['Date/Time (Eastern)'])
            df.to_pickle(cache_file)

        df = df.reset_index(drop=True)
        try: df['DateTime_UTC'] = df['Date/Time (Eastern)'].dt.tz_localize('America/New_York', ambiguous='infer', nonexistent='shift_forward').dt.tz_convert('UTC')
        except: df['DateTime_UTC'] = df['Date/Time (Eastern)']
        df['UTC_Year'] = df['DateTime_UTC'].dt.year
        df = df[(df['UTC_Year'] >= start_year) & (df['UTC_Year'] <= end_year)].copy()
        df['MM-DD'] = df['DateTime_UTC'].dt.strftime('%m-%d')
        mask_dew = df['temp_f'].notna() & df['dew_f'].notna()
        df['RH'] = df['RH'].fillna(get_relative_humidity((df.loc[mask_dew, 'temp_f'] - 32) * 5/9, (df.loc[mask_dew, 'dew_f'] - 32) * 5/9))
        df['Heat Index (NWS)'], df['Wind Chill (NWS)'] = np.nan, np.nan
        mask_hi, mask_wc = df['temp_f'].notna() & df['RH'].notna(), df['temp_f'].notna() & df['wind_kts'].notna()
        if mask_hi.any(): df.loc[mask_hi, 'Heat Index (NWS)'] = stepwise_round(calculate_nws_heat_index(df.loc[mask_hi, 'temp_f'].values, df.loc[mask_hi, 'RH'].values))
        if mask_wc.any(): df.loc[mask_wc, 'Wind Chill (NWS)'] = stepwise_round(calculate_nws_wind_chill(df.loc[mask_wc, 'temp_f'].values, df.loc[mask_wc, 'wind_kts'].values))

        def calculate_stats(data_df, value_col, agg_func):
            valid_df = data_df.dropna(subset=[value_col]).sort_values(by=['MM-DD', value_col, 'DateTime_UTC'], ascending=[True, agg_func == 'min', True])
            if valid_df.empty: return pd.DataFrame()
            stats = valid_df.groupby('MM-DD').agg(Value=(value_col, agg_func), Sample_Count=('UTC_Year', 'nunique')).reset_index()
            result = pd.merge(stats, valid_df.drop_duplicates(subset=['MM-DD'])[['MM-DD', 'DateTime_UTC']], on='MM-DD', how='left')
            result['Coverage (%)'] = (result['Sample_Count'] / total_years) * 100
            return result

        def format_final(stats_df, val_name, date_name):
            if stats_df.empty: return pd.DataFrame()
            merged = pd.merge(ref_df, stats_df, on='MM-DD', how='left')
            merged['Sample_Count'] = merged['Sample_Count'].fillna(0).astype(int)
            merged['Coverage (%)'] = merged['Coverage (%)'].fillna(0).round(0).astype(int).astype(str) + "%"
            mask = merged['Sample_Count'] < min_samples
            merged.loc[mask, 'Value'], merged.loc[mask, 'DateTime_UTC'] = np.nan, np.nan
            merged['DateTime_UTC'] = merged['DateTime_UTC'].dt.strftime('%Y-%m-%d %H:%M:%S UTC')
            merged = merged.rename(columns={'Value': val_name, 'DateTime_UTC': date_name})
            res = merged[['MM-DD', val_name, date_name, 'Coverage (%)', 'Sample_Count']].copy()
            res.insert(0, 'Station', sid)
            res[val_name] = pd.to_numeric(res[val_name], errors='coerce').astype('Int64')
            return res

        all_hi.append(format_final(calculate_stats(df, 'Heat Index (NWS)', 'max'), 'Max Heat Index', 'Date/Time of Max'))
        all_wc.append(format_final(calculate_stats(df, 'Wind Chill (NWS)', 'min'), 'Min Wind Chill', 'Date/Time of Min'))
    return pd.concat(all_hi, ignore_index=True) if all_hi else pd.DataFrame(), pd.concat(all_wc, ignore_index=True) if all_wc else pd.DataFrame()

def fetch_and_calc_fixed_thresholds(stations_dict, is_heat=True):
    all_data = []
    for sid, cfg in stations_dict.items():
        if not cfg.get('ghcn'): continue
        try:
            df = incremental_acis_daily(sid, cfg, "acis_daily").rename(columns={"Official_Max_Temp": "Max Temp", "Official_Min_Temp": "Min Temp"}).dropna(subset=['Date'])
            if df.empty: continue

            if not is_heat:
                df['Season'] = df['Date'].apply(lambda d: d.year if d.month >= 7 else d.year - 1)
                df['DayIdx'] = df.apply(lambda r: (r['Date'] - datetime.datetime(int(r['Season']), 7, 1)).days, axis=1)
                total_seasons = df['Season'].nunique()

                for t in [60, 50, 40, 35, 32, 28]:
                    c_days = df[df['Min Temp'] <= t]
                    if c_days.empty: continue
                    stats = c_days.groupby('Season')['DayIdx'].agg(['min', 'max'])
                    avg_first = (datetime.datetime(2023, 7, 1) + pd.Timedelta(days=int(round(stats['min'].mean())))).strftime('%b %d')
                    avg_last = (datetime.datetime(2023, 7, 1) + pd.Timedelta(days=int(round(stats['max'].mean())))).strftime('%b %d')
                    all_data.append({'Station': sid, 'County': cfg.get('county', 'Unknown'), 'Threshold': f"Min Temp ≤ {t}°F", 'Average First Date': avg_first, 'Average Last Date': avg_last, 'Seasons Occurred': f"{len(stats)} / {total_seasons}"})
            else:
                df['Year'] = df['Date'].dt.year
                df['DayOfYear'] = df['Date'].dt.dayofyear
                total_years = df['Year'].nunique()

                for t, col in [(70, 'Min Temp'), (75, 'Min Temp'), (80, 'Max Temp'), (90, 'Max Temp'), (95, 'Max Temp'), (100, 'Max Temp')]:
                    w_days = df[df[col] >= t]
                    if w_days.empty: continue
                    stats = w_days.groupby('Year')['DayOfYear'].agg(['min', 'max'])
                    avg_first = (datetime.datetime(2024, 1, 1) + pd.Timedelta(days=int(round(stats['min'].mean()))-1)).strftime('%b %d')
                    avg_last = (datetime.datetime(2024, 1, 1) + pd.Timedelta(days=int(round(stats['max'].mean()))-1)).strftime('%b %d')
                    all_data.append({'Station': sid, 'County': cfg.get('county', 'Unknown'), 'Threshold': f"{col} ≥ {t}°F", 'Average First Date': avg_first, 'Average Last Date': avg_last, 'Seasons Occurred': f"{len(stats)} / {total_years}"})
        except: pass
    return pd.DataFrame(all_data)

def calculate_1991_2020_climatology(stations_dict):
    days_template, all_results = pd.date_range(start='2020-01-01', end='2020-12-31'), []
    for sid, cfg in stations_dict.items():
        if not cfg.get('ghcn'): continue
        try:
            res = session.post("https://data.rcc-acis.org/StnData", json={"sid": cfg.get('ghcn'), "sdate": "1991-01-01", "edate": "2020-12-31", "elems": [{"name": "maxt", "units": "F"}, {"name": "mint", "units": "F"}]}, timeout=30)
            df = pd.DataFrame(res.json().get('data', []), columns=['Date', 'Max Temp', 'Min Temp']).replace(['M', 'T', 'S'], np.nan).dropna(subset=['Date'])
            df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
            df['Max Temp'], df['Min Temp'] = pd.to_numeric(df['Max Temp'], errors='coerce'), pd.to_numeric(df['Min Temp'], errors='coerce')
            df['Month'], df['Day'] = df['Date'].dt.month, df['Date'].dt.day
            for temp_col in ['Max Temp', 'Min Temp']:
                df_temp = df.dropna(subset=[temp_col])
                for day_date in days_template:
                    daily_data = df_temp[(df_temp['Month'] == day_date.month) & (df_temp['Day'] == day_date.day)]
                    if daily_data.empty: continue
                    vals = daily_data[temp_col]
                    all_results.append({
                        'Station': sid, 'Variable': temp_col, 'Date': day_date.strftime('%d-%b'), 'Day_#': day_date.dayofyear,
                        'Min': vals.min(), 'P05': np.nanpercentile(vals, 5), 'P10': np.nanpercentile(vals, 10), 'P25': np.nanpercentile(vals, 25), 'Median': np.nanmedian(vals), 'Mean': vals.mean(),
                        'P75': np.nanpercentile(vals, 75), 'P90': np.nanpercentile(vals, 90), 'P95': np.nanpercentile(vals, 95), 'Max': vals.max(),
                        'Years of Min': ", ".join(daily_data[daily_data[temp_col] == vals.min()]['Date'].dt.year.astype(str).unique()), 'Years of Max': ", ".join(daily_data[daily_data[temp_col] == vals.max()]['Date'].dt.year.astype(str).unique())
                    })
        except: pass
    if all_results:
        res_df = pd.DataFrame(all_results)
        res_df[['Min', 'P05', 'P10', 'P25', 'Median', 'Mean', 'P75', 'P90', 'P95', 'Max']] = res_df[['Min', 'P05', 'P10', 'P25', 'Median', 'Mean', 'P75', 'P90', 'P95', 'Max']].round(0).astype(int)
        return res_df
    return pd.DataFrame()

def fetch_fixed_freqs(stations_dict):
    all_results = []
    for sid, cfg in stations_dict.items():
        try:
            df = incremental_acis_daily(sid, cfg, "acis_daily").rename(columns={"Official_Max_Temp": "Max Temp", "Official_Min_Temp": "Min Temp"}).dropna(subset=['Date'])
            df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
            df['Max Temp'], df['Min Temp'] = pd.to_numeric(df['Max Temp'], errors='coerce'), pd.to_numeric(df['Min Temp'], errors='coerce')
            def process_f(d_sub, p_name):
                d_sub['Month'] = d_sub['Date'].dt.month
                v_min, v_max = d_sub.groupby('Month')['Min Temp'].count(), d_sub.groupby('Month')['Max Temp'].count()
                threshs = {'Min Temp <= 40°F': (d_sub['Min Temp'] <= 40), 'Min Temp <= 35°F': (d_sub['Min Temp'] <= 35), 'Min Temp <= 32°F': (d_sub['Min Temp'] <= 32), 'Min Temp <= 30°F': (d_sub['Min Temp'] <= 30), 'Min Temp <= 27°F': (d_sub['Min Temp'] <= 27), 'Max Temp >= 95°F': (d_sub['Max Temp'] >= 95), 'Max Temp >= 98°F': (d_sub['Max Temp'] >= 98), 'Max Temp >= 100°F': (d_sub['Max Temp'] >= 100)}
                res = []
                for m in range(1, 13):
                    row = {'Station': sid, 'County': cfg.get('county'), 'Period': p_name, 'Month': calendar.month_name[m], 'Valid Min Days': v_min.get(m,0), 'Valid Max Days': v_max.get(m,0)}
                    for n, s in threshs.items():
                        cnt, d = s[d_sub['Month'] == m].sum(), row['Valid Min Days'] if 'Min' in n else row['Valid Max Days']
                        row[f'{n} (Count)'], row[f'{n} (%)'] = cnt, f"{int(round(cnt/d*100))}%" if d > 0 else "0%"
                    res.append(row)
                t_min, t_max = d_sub['Min Temp'].count(), d_sub['Max Temp'].count()
                tr = {'Station': sid, 'County': cfg.get('county'), 'Period': p_name, 'Month': 'Total', 'Valid Min Days': t_min, 'Valid Max Days': t_max}
                for n, s in threshs.items():
                    cnt, d = s.sum(), t_min if 'Min' in n else t_max
                    tr[f'{n} (Count)'], tr[f'{n} (%)'] = cnt, f"{int(round(cnt/d*100))}%" if d > 0 else "0%"
                res.append(tr)
                return res
            all_results.extend(process_f(df, 'Full POR'))
            all_results.extend(process_f(df[(df['Date'] >= pd.Timestamp('1991-01-01')) & (df['Date'] <= pd.Timestamp('2020-12-31'))].copy(), '1991-2020 Climatology'))
        except: pass
    return pd.DataFrame(all_results)

def apply_qc(df, acis_df, monthly_dew_ceiling=None):
    df = df.sort_values('datetime').copy()
    df = df[(df['temp_f'] >= 10) & (df['temp_f'] <= 115) & (df['dew_f'] >= -20) & (df['dew_f'] <= 86.0) & (df['RH'] >= 2) & (df['RH'] <= 100)]
    if not acis_df.empty and 'Official_Max_Temp' in acis_df.columns:
        df['Date_Only'] = pd.to_datetime(df['datetime'].dt.date)
        df = df.merge(acis_df[['Date', 'Official_Max_Temp', 'Official_Min_Temp']], left_on='Date_Only', right_on='Date', how='left')
        over_max, under_min = df['Official_Max_Temp'].notna() & (df['temp_f'] > df['Official_Max_Temp']), df['Official_Min_Temp'].notna() & (df['temp_f'] < df['Official_Min_Temp'])
        df.loc[over_max, 'temp_f'], df.loc[under_min, 'temp_f'] = df.loc[over_max, 'Official_Max_Temp'], df.loc[under_min, 'Official_Min_Temp']
        df.loc[over_max | under_min, 'dew_f'] = np.minimum(df.loc[over_max | under_min, 'dew_f'], df.loc[over_max | under_min, 'temp_f'])
        df.loc[over_max | under_min, 'RH'] = get_relative_humidity((df.loc[over_max | under_min, 'temp_f'] - 32) * 5/9, (df.loc[over_max | under_min, 'dew_f'] - 32) * 5/9)
        df = df.drop(columns=['Date_Only', 'Date', 'Official_Max_Temp', 'Official_Min_Temp'])
        df = df[(df['RH'] >= 2) & (df['RH'] <= 100)]
    df['Tw_f'] = calculate_stull_wet_bulb_f(df['temp_f'], df['RH'])
    df = df[(df['Tw_f'] <= 86.5) & (df['Tw_f'] <= df['temp_f'] + 1.0)].drop(columns=['Tw_f'])
    df['spread'] = df['temp_f'] - df['dew_f']
    if 'metar' in df.columns:
        df = df[~(df['metar'].astype(str).str.contains(r"RA|DZ|BR", regex=True) & (df['temp_f'] >= 75.0) & (df['spread'] <= 1.5))]
        df = df.set_index('datetime')
        is_rain = df['metar'].astype(str).str.contains(r"RA|DZ|BR", regex=True)
        df = df[~((is_rain.rolling('60min').max().shift(1).fillna(0) == 1) & (~is_rain) & (df['temp_f'] >= 85.0) & (df['spread'] <= 5.0))].reset_index()
    df = df[~((df['temp_f'] >= 92.0) & (df['spread'] <= 6.0))].drop(columns=['spread']).set_index('datetime').sort_index()
    t_diff, t_raw, d_raw = df.index.to_series().diff(), df['temp_f'].diff(), df['dew_f'].diff()
    is_n = (df.index.hour < 7) | (df.index.hour >= 18)
    spikes = (is_n & (t_raw > 6.0) & (t_diff <= pd.Timedelta(minutes=35))) | ((~is_n) & (t_raw > 12.0) & (t_diff <= pd.Timedelta(minutes=65))) | ((t_raw < -20.0) & (t_diff <= pd.Timedelta(minutes=35))) | ((d_raw >= 6.0) & (t_diff <= pd.Timedelta(minutes=65))) | ((d_raw >= 4.0) & ((df['dew_f'].shift(-1) - df['dew_f']) <= -4.0) & ((t_diff + (df.index.to_series().shift(-1) - df.index.to_series())) <= pd.Timedelta(minutes=65)))
    df = df[~spikes].reset_index()
    is_hurricane = (df['datetime'].dt.month >= 6) & (df['datetime'].dt.month <= 11)
    df['wind_kts'] = np.where(is_hurricane & (df['wind_kts'] > 130.3), 130.3, np.where((~is_hurricane) & (df['wind_kts'] > 73.9), 73.9, df['wind_kts']))
    df['month'] = df['datetime'].dt.month
    return df[df['dew_f'] <= (df.groupby('month')['dew_f'].transform(lambda x: x.quantile(0.999)) if monthly_dew_ceiling is None else df['month'].map(monthly_dew_ceiling))].drop(columns=['month']).sort_values('datetime')

def get_live_awc_data(station_id, hours_back=72):
    try:
        res = session.get(f"https://aviationweather.gov/api/data/metar?ids={station_id if station_id.startswith('K') else f'K{station_id}'}&format=json&hours={hours_back}", timeout=10)
        if res.status_code != 200 or not res.json(): return pd.DataFrame()
        df = pd.DataFrame(res.json())
        df['datetime'] = pd.to_datetime(df['receiptTime'], utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
        df['temp_f'], df['dew_f'] = (pd.to_numeric(df['temp'], errors='coerce') * 9/5) + 32, (pd.to_numeric(df['dewp'], errors='coerce') * 9/5) + 32
        df['wind_kts'], df['wind_dir'], df['metar'] = pd.to_numeric(df['wspd'], errors='coerce'), pd.to_numeric(df['wdir'], errors='coerce'), df.get('rawOb', '')
        df['skyc1'] = df.get('clouds', pd.Series(dtype=object)).apply(lambda c: c[0].get('cover', 'CLR') if isinstance(c, list) and len(c)>0 else 'CLR')
        df['RH'] = get_relative_humidity((df['temp_f']-32)*5/9, (df['dew_f']-32)*5/9)
        return df[['datetime', 'temp_f', 'dew_f', 'RH', 'wind_kts', 'wind_dir', 'skyc1', 'metar']].dropna(subset=['temp_f', 'dew_f'])
    except: return pd.DataFrame()

def fetch_cached_asos_data(sid, start_year, end_year):
    cache_file = os.path.join(CACHE_DIR, f"{sid}_asos_hourly_cache.pkl")
    archive_cutoff = pd.Timestamp.now('America/New_York').tz_localize(None) - pd.Timedelta(days=OVERLAP_DAYS)
    def fetch_range(start_dt, end_dt):
        try:
            r = session.get(f"https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?station={sid[1:]}&data=tmpf&data=dwpf&data=relh&data=sknt&data=drct&data=skyc1&data=metar&year1={start_dt.year}&month1={start_dt.month}&day1={start_dt.day}&year2={end_dt.year}&month2={end_dt.month}&day2={end_dt.day}&tz=America/New_York&format=onlycomma", timeout=90)
            if r.status_code != 200 or not r.text.strip(): return pd.DataFrame()
            out = pd.read_csv(io.StringIO(r.text), parse_dates=['valid']).replace('M', np.nan).rename(columns={'valid':'datetime','tmpf':'temp_f','dwpf':'dew_f','sknt':'wind_kts','drct':'wind_dir'})
            for c in ['temp_f','dew_f','relh','wind_kts','wind_dir']:
                if c in out: out[c] = pd.to_numeric(out[c], errors='coerce')
            out['RH'] = out['relh'] if 'relh' in out else get_relative_humidity((out['temp_f']-32)*5/9, (out['dew_f']-32)*5/9)
            if out['RH'].isna().all(): out['RH'] = get_relative_humidity((out['temp_f']-32)*5/9, (out['dew_f']-32)*5/9)
            else: out['RH'] = out['RH'].fillna(get_relative_humidity((out['temp_f']-32)*5/9, (out['dew_f']-32)*5/9))
            if 'skyc1' not in out: out['skyc1'] = 'CLR'
            if 'metar' not in out: out['metar'] = ''
            return out[['datetime','temp_f','dew_f','RH','wind_kts','wind_dir','skyc1','metar']].dropna(subset=['datetime','temp_f','dew_f'])
        except: return pd.DataFrame()

    cached = pd.DataFrame(columns=['datetime','temp_f','dew_f','RH','wind_kts','wind_dir','skyc1','metar'])
    if os.path.exists(cache_file):
        cached = pd.read_pickle(cache_file)
        cached['datetime'] = pd.to_datetime(cached['datetime'], errors='coerce')
        if pd.isna(cached['datetime'].max()):
            cached = pd.DataFrame()
        else:
            start_dt = max(pd.Timestamp(start_year, 1, 1), cached['datetime'].max() - pd.Timedelta(days=max(OVERLAP_DAYS, RECENT_DAYS)))
            if start_dt <= archive_cutoff:
                fresh = fetch_range(start_dt, archive_cutoff)
                if not fresh.empty:
                    cached = pd.concat([cached, fresh], ignore_index=True).drop_duplicates('datetime', keep='last').sort_values('datetime').reset_index(drop=True)
                    _save_pickle(cached, cache_file)
    else:
        chunks = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            for result in ex.map(lambda yr: fetch_range(datetime.datetime(yr,1,1), min(datetime.datetime(yr+1,1,1), archive_cutoff.to_pydatetime())), list(range(start_year, archive_cutoff.year + 1))):
                if result is not None and not result.empty: chunks.append(result)
        cached = pd.concat(chunks, ignore_index=True).drop_duplicates('datetime', keep='last').sort_values('datetime').reset_index(drop=True) if chunks else pd.DataFrame(columns=['datetime','temp_f','dew_f','RH','wind_kts','wind_dir','skyc1','metar'])
        if not cached.empty: _save_pickle(cached, cache_file)

    live_df = get_live_awc_data(sid, hours_back=72)
    if not live_df.empty:
        return pd.concat([cached, live_df], ignore_index=True).drop_duplicates(subset=['datetime'], keep='last').sort_values('datetime').reset_index(drop=True)
    return cached

def fetch_iem_realtime_500mb_heights(sy, ey, station="KXMR"):
    cache_path = os.path.join(CACHE_DIR, f"hgt_500mb_{station}_{CACHE_VERSION}.pkl")
    cached = _read_pickle(cache_path, ['Date','HGT_500mb'])
    def parse_hgt(response_text):
        raw = pd.read_csv(io.StringIO(response_text), low_memory=False, on_bad_lines='skip')
        raw.columns = raw.columns.str.strip()
        if not {'pressure_mb','height_m','validUTC'}.issubset(raw.columns): return pd.DataFrame(columns=['Date','HGT_500mb'])
        raw['pressure_mb'], raw['validUTC'] = pd.to_numeric(raw['pressure_mb'], errors='coerce'), pd.to_datetime(raw['validUTC'], errors='coerce')
        raw = raw[raw['pressure_mb'].eq(500.0)].dropna(subset=['validUTC']).copy()
        raw['Date'] = pd.to_datetime(raw['validUTC'].dt.tz_localize('UTC').dt.tz_convert('America/New_York').dt.date) if raw['validUTC'].dt.tz is None else pd.to_datetime(raw['validUTC'].dt.tz_convert('America/New_York').dt.date)
        raw['HGT_500mb'] = pd.to_numeric(raw['height_m'], errors='coerce')
        return raw.dropna(subset=['HGT_500mb']).groupby('Date')['HGT_500mb'].mean().reset_index()
    if cached.empty:
        pieces = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            def _fetch_raob_yr(yr):
                r = session.get(f"https://mesonet.agron.iastate.edu/cgi-bin/request/raob.py?station={station}&sts={yr}-01-01T00%3A00&ets={yr}-12-31T23%3A59", timeout=60)
                return parse_hgt(r.text) if r.status_code == 200 else pd.DataFrame()
            for part in ex.map(_fetch_raob_yr, range(sy, ey + 1)):
                if part is not None and not part.empty: pieces.append(part)
        cached = pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame(columns=['Date','HGT_500mb'])
    else:
        cached['Date'] = pd.to_datetime(cached['Date'], errors='coerce').dt.tz_localize(None).dt.normalize()
        if pd.notna(cached['Date'].max()) and max(pd.Timestamp(sy, 1, 1), cached['Date'].max() - pd.Timedelta(days=max(OVERLAP_DAYS, RECENT_DAYS))) <= pd.Timestamp.now('America/New_York').tz_localize(None):
            try:
                start_raob = max(pd.Timestamp(sy, 1, 1), cached['Date'].max() - pd.Timedelta(days=max(OVERLAP_DAYS, RECENT_DAYS)))
                end_raob = pd.Timestamp.now('America/New_York').tz_localize(None)
                r = session.get(f"https://mesonet.agron.iastate.edu/cgi-bin/request/raob.py?station={station}&sts={start_raob:%Y-%m-%d}T00%3A00&ets={end_raob:%Y-%m-%d}T23%3A59", timeout=60)
                if r.status_code == 200 and not parse_hgt(r.text).empty:
                    cached = pd.concat([cached, parse_hgt(r.text)], ignore_index=True)
            except: pass
    if not cached.empty:
        cached['Date'] = pd.to_datetime(cached['Date'], errors='coerce').dt.tz_localize(None).dt.normalize()
        cached = cached.dropna(subset=['Date']).drop_duplicates('Date', keep='last').sort_values('Date').reset_index(drop=True)
        _save_pickle(cached, cache_path)
        result = cached.set_index('Date').resample('D').mean()
        result['HGT_500mb'] = result['HGT_500mb'].interpolate(method='linear', limit=30)
        return result.reset_index()
    return pd.DataFrame(columns=['Date','HGT_500mb'])

def fetch_soil_moisture(lat, lon, sy, ey, station_id=None):
    path = os.path.join(CACHE_DIR, f"{station_id or str(lat)+'_'+str(lon)}_soil_{CACHE_VERSION}.pkl")
    old = _read_pickle(path, ['Date','Soil_Moisture'])
    today = pd.Timestamp.now('America/New_York').date()
    start = datetime.date(sy, 1, 1) if old.empty else max(datetime.date(sy, 1, 1), (pd.to_datetime(old['Date']).max() - pd.Timedelta(days=max(OVERLAP_DAYS, RECENT_DAYS))).date())
    if start <= today:
        try:
            fresh = pd.DataFrame(list(session.get(f"https://power.larc.nasa.gov/api/temporal/daily/point?parameters=GWETROOT&community=RE&longitude={lon}&latitude={lat}&start={start:%Y%m%d}&end={today:%Y%m%d}&format=JSON", timeout=60).json()['properties']['parameter']['GWETROOT'].items()), columns=['Date_Str','Soil_Moisture'])
            fresh['Date'] = pd.to_datetime(fresh['Date_Str'], format='%Y%m%d')
            old = _merge_date_cache(old, fresh[['Date','Soil_Moisture']].replace(-999.0, np.nan))
            _save_pickle(old, path)
        except: pass
    return old

def fetch_ndbc_buoy_direct(sy, ey, buoy='41009'):
    cache_path = os.path.join(CACHE_DIR, f"buoy_{buoy}_{CACHE_VERSION}.pkl")
    cached = _read_pickle(cache_path, ['Date','Buoy_SST','Buoy_ATMP'])
    def fetch_period(start_utc, end_utc):
        try:
            response = session.get(f"https://coastwatch.pfeg.noaa.gov/erddap/tabledap/cwwcNDBCMet.csvp?time,wtmp,atmp,station&station=%22{buoy}%22&time%3E%3D{start_utc}&time%3C%3D{end_utc}", timeout=60)
            if response.status_code != 200: return pd.DataFrame()
            raw = pd.read_csv(io.StringIO(response.text))
            if raw.empty: return pd.DataFrame()
            raw.columns = [c.split(' ')[0].strip() for c in raw.columns]
            raw['Date'] = pd.to_datetime(pd.to_datetime(raw['time'], utc=True).dt.tz_convert('America/New_York').dt.date)
            raw['wtmp'], raw['atmp'] = pd.to_numeric(raw['wtmp'], errors='coerce'), pd.to_numeric(raw['atmp'], errors='coerce')
            daily = raw.dropna(subset=['wtmp','atmp']).groupby('Date')[['wtmp','atmp']].mean().reset_index()
            daily['Buoy_SST'], daily['Buoy_ATMP'] = daily['wtmp']*1.8+32, daily['atmp']*1.8+32
            return daily[['Date','Buoy_SST','Buoy_ATMP']]
        except: return pd.DataFrame(columns=['Date','Buoy_SST','Buoy_ATMP'])

    if cached.empty:
        parts = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            for part in ex.map(lambda yr: fetch_period(f"{yr}-01-01T00:00:00Z", f"{yr}-12-31T23:59:59Z"), range(sy, ey + 1)):
                if part is not None and not part.empty: parts.append(part)
        cached = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=['Date','Buoy_SST','Buoy_ATMP'])
    else:
        cached['Date'] = pd.to_datetime(cached['Date'], errors='coerce').dt.tz_localize(None).dt.normalize()
        if pd.notna(cached['Date'].max()):
            fresh = fetch_period(
                max(pd.Timestamp(sy, 1, 1), cached['Date'].max() - pd.Timedelta(days=max(OVERLAP_DAYS, RECENT_DAYS))).tz_localize('America/New_York').tz_convert('UTC').strftime('%Y-%m-%dT%H:%M:%SZ'),
                pd.Timestamp.now(tz='UTC').strftime('%Y-%m-%dT%H:%M:%SZ')
            )
            if not fresh.empty: cached = pd.concat([cached, fresh], ignore_index=True)
    if not cached.empty:
        cached['Date'] = pd.to_datetime(cached['Date'], errors='coerce').dt.tz_localize(None).dt.normalize()
        cached = cached.dropna(subset=['Date']).drop_duplicates('Date', keep='last').sort_values('Date').reset_index(drop=True)
        _save_pickle(cached, cache_path)
    return cached

def fetch_dynamic_wpc_heatrisk(ghcn_id, sy, ey):
    if not ghcn_id: return pd.DataFrame(columns=['Date','HeatRisk'])
    def fetch_year(yr):
        for version in ['v3.0','v2.9','v2.8','v2.6','']:
            try:
                df = pd.read_csv(f"https://www.wpc.ncep.noaa.gov/heatrisk/historical/data/{yr}/HeatRisk-{version}-{ghcn_id}-{yr}.csv" if version else f"https://www.wpc.ncep.noaa.gov/heatrisk/historical/data/{yr}/HeatRisk-{ghcn_id}-{yr}.csv")
                df.columns = [c.strip().lower() for c in df.columns]
                if {'date','heatrisk'}.issubset(df.columns):
                    df = df.rename(columns={'date':'Date','heatrisk':'HeatRisk'})
                    df['Date'], df['HeatRisk'] = pd.to_datetime(df['Date'], errors='coerce').dt.tz_localize(None).dt.normalize(), pd.to_numeric(df['HeatRisk'], errors='coerce')
                    return df[['Date','HeatRisk']].dropna(subset=['Date'])
            except: continue
        return pd.DataFrame(columns=['Date','HeatRisk'])
    return incremental_yearly_cache(f"heatrisk_{ghcn_id}_{CACHE_VERSION}.pkl", fetch_year, sy, ey, refresh_end_year=False)

def backfill_wpc_archive_geotiffs(stations_dict, start_year=2026):
    try:
        import rasterio
        from pyproj import Transformer
        from rasterio.io import MemoryFile
        from shapely.geometry import Point, Polygon
    except: return {}
    csv_data = {}
    for sid, cfg in stations_dict.items():
        csv_path = cfg.get('heatrisk') or os.path.join(CACHE_DIR, f"{sid}_heatrisk_archive.csv")
        try:
            df = pd.read_csv(csv_path) if os.path.exists(csv_path) else pd.DataFrame()
            date_col = next((c for c in df.columns if str(c).strip().lower() == 'date'), next((c for c in df.columns if 'date' in str(c).lower()), None)) or 'Date'
            hr_col = next((c for c in df.columns if str(c).strip().lower() in {'heatrisk', 'heat risk', 'heat_risk', 'wpc_heatrisk', 'nws_heatrisk', 'heatrisk_level', 'heatrisk category'}), next((c for c in df.columns if 'heat' in str(c).lower() and 'risk' in str(c).lower() and 'flag' not in str(c).lower()), None)) or 'HeatRisk'
            df = df.rename(columns={date_col: 'Date', hr_col: 'HeatRisk'}) if date_col != 'Date' or hr_col != 'HeatRisk' else df
            df['Date'], df['HeatRisk'] = pd.to_datetime(df.get('Date', pd.NaT), errors='coerce').dt.tz_localize(None).dt.normalize(), pd.to_numeric(df.get('HeatRisk', np.nan), errors='coerce')
            df = df.dropna(subset=['Date']).copy()
            df['Standard_Date'] = df['Date'].dt.strftime('%Y-%m-%d')
        except: df = pd.DataFrame(columns=['Date', 'HeatRisk', 'Standard_Date'])
        csv_data[sid] = {'df': df, 'date_col': 'Date', 'path': csv_path, 'lat': float(cfg['lat']), 'lon': float(cfg['lon'])}

    session_hr = requests.Session()
    session_hr.headers.update({"User-Agent": "Mozilla/5.0", "Accept": "*/*"})
    eastern_now = pd.Timestamp.now('America/New_York')
    start_date = max(datetime.date(start_year, 1, 1), (eastern_now - datetime.timedelta(days=max(OVERLAP_DAYS, RECENT_DAYS) + 1)).date())
    end_date = eastern_now.date()
    recent_dates = {(end_date - datetime.timedelta(days=i)).strftime('%Y-%m-%d') for i in range(max(OVERLAP_DAYS, RECENT_DAYS) + 1)}

    def upsert_value(sid, d_str, value):
        csv_data[sid]['df'] = pd.concat([csv_data[sid]['df'][csv_data[sid]['df']['Standard_Date'].ne(d_str)] if not csv_data[sid]['df'].empty and 'Standard_Date' in csv_data[sid]['df'].columns else csv_data[sid]['df'], pd.DataFrame([{'Date': pd.Timestamp(d_str), 'HeatRisk': int(round(float(value))), 'Standard_Date': d_str}])], ignore_index=True)

    curr_date = start_date
    while curr_date <= end_date:
        d_str, d_url_str = curr_date.strftime('%Y-%m-%d'), curr_date.strftime('%Y%m%d')
        missing_stations = [sid for sid, data in csv_data.items() if data['df'].empty or 'Standard_Date' not in data['df'].columns or data['df'][data['df']['Standard_Date'].eq(d_str)].empty or not pd.to_numeric(data['df'][data['df']['Standard_Date'].eq(d_str)]['HeatRisk'], errors='coerce').between(0, 4, inclusive='both').any() or d_str in recent_dates]
        if missing_stations:
            tif_success_stations = set()
            try:
                res = session_hr.get(f"https://www.wpc.ncep.noaa.gov/heatrisk/data/archive/HeatRisk_CONUS_{d_url_str}.tif", timeout=30)
                if res.status_code == 200 and res.content:
                    with MemoryFile(res.content) as memfile:
                        with memfile.open() as src:
                            transformer, band = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True), src.read(1, masked=True)
                            for sid in missing_stations:
                                try:
                                    row, col = src.index(*transformer.transform(csv_data[sid]['lon'], csv_data[sid]['lat']))
                                    if 0 <= row < src.height and 0 <= col < src.width:
                                        candidates = [( (rr-row)**2 + (cc-col)**2, float(band[rr, cc]) ) for rr in range(max(0, row-2), min(src.height, row+3)) for cc in range(max(0, col-2), min(src.width, col+3)) if not np.ma.is_masked(band[rr, cc]) and np.isfinite(float(band[rr, cc])) and 0 <= float(band[rr, cc]) <= 4]
                                        if candidates: upsert_value(sid, d_str, sorted(candidates, key=lambda z: z[0])[0][1]); tif_success_stations.add(sid)
                                except: pass
            except: pass
            if [sid for sid in missing_stations if sid not in tif_success_stations]:
                try:
                    res_kml = session_hr.get(f"https://www.wpc.ncep.noaa.gov/heatrisk/data/archive/HeatRisk_CONUS_{d_url_str}.kml", timeout=30)
                    if res_kml.status_code == 200 and res_kml.content:
                        polygons_by_level = []
                        for elem in ET.fromstring(res_kml.content).iter():
                            if elem.tag.split('}')[-1] != 'Placemark': continue
                            name_str, coord_elems = "", []
                            for child in elem.iter():
                                if child.tag.split('}')[-1] in ['name', 'description'] and child.text: name_str += child.text + " "
                                elif child.tag.split('}')[-1] == 'coordinates' and child.text: coord_elems.append(child.text)
                            level, lower_name = None, name_str.lower()
                            for lvl in range(5):
                                if any(x in lower_name for x in [f"level {lvl}", f"cat {lvl}", f"category {lvl}"]): level = lvl; break
                            if level is None: level = 4 if 'extreme' in lower_name else 3 if 'major' in lower_name else 2 if 'moderate' in lower_name else 1 if 'minor' in lower_name else 0 if 'little' in lower_name or 'no risk' in lower_name else None
                            if level is not None:
                                for coords_text in coord_elems:
                                    pts = [(float(p.split(',')[0]), float(p.split(',')[1])) for p in coords_text.strip().split() if len(p.split(',')) >= 2]
                                    if len(pts) >= 3: polygons_by_level.append((level, Polygon(pts)))
                        for sid in [sid for sid in missing_stations if sid not in tif_success_stations]:
                            pt = Point(csv_data[sid]['lon'], csv_data[sid]['lat'])
                            for lvl, poly in sorted(polygons_by_level, key=lambda item: item[0], reverse=True):
                                if poly.contains(pt) or poly.intersects(pt): upsert_value(sid, d_str, lvl); break
                except: pass
        curr_date += datetime.timedelta(days=1)

    for sid, data in csv_data.items():
        if 'Standard_Date' in data['df'].columns: data['df'] = data['df'].drop_duplicates(subset=['Standard_Date'], keep='last').sort_values('Standard_Date')
        try:
            os.makedirs(os.path.dirname(data['path']), exist_ok=True)
            data['df'].drop(columns=['Standard_Date'], errors='ignore').to_csv(data['path'], index=False)
        except: pass
    return csv_data

def apply_daily_rollups(cfg, df, daily_acis, sid, hr_df, hr_local_mem=None, start_date=None, monthly_dew_ceiling=None, climatology_df=None):
    df = apply_qc(df, daily_acis, monthly_dew_ceiling=monthly_dew_ceiling)
    hourly_source = df[['datetime', 'temp_f', 'dew_f', 'RH']].copy().set_index('datetime').sort_index()
    hourly_source['Hourly_HI'] = calculate_nws_heat_index(hourly_source['temp_f'].values, hourly_source['RH'].values)
    hdf = hourly_source.resample('h').agg(temp_f=('temp_f', 'max'), min_temp_f=('temp_f', 'min'), dew_f=('dew_f', 'max'), mean_dew_f=('dew_f', 'mean'), hourly_hi=('Hourly_HI', 'max'))
    is_ovn = pd.Series((hdf.index.hour >= 22) | (hdf.index.hour < 7), index=hdf.index)
    hdf['is_ovn'] = is_ovn.astype(int)
    for t in [75, 80, 85]: hdf[f'overnight_ge_{t}'] = ((hdf['temp_f'] >= t) & is_ovn).astype(int)
    for t in [95, 100]: hdf[f'temp_ge_{t}'] = (hdf['temp_f'] >= t).astype(int)
    for t in [100, 105, 108, 113]: hdf[f'hi_ge_{t}'] = (hdf['hourly_hi'] >= t).astype(int)
    for t in [70, 75, 80]: hdf[f'dew_ge_{t}'] = (hdf['dew_f'] >= t).astype(int)
    hdf['Date'] = pd.to_datetime(hdf.index.date)
    d_agg = hdf.groupby('Date').agg(**{'ASOS Min Temp': ('min_temp_f', 'min'), 'Overnight Min Temp': ('min_temp_f', lambda x: x[is_ovn.reindex(x.index, fill_value=False)].min() if len(x) else np.nan), 'Max Dewpoint': ('dew_f', 'max'), 'Mean_Dewpoint': ('mean_dew_f', 'mean'), 'Hours_ge_75': ('overnight_ge_75', 'sum'), 'Hours_ge_95': ('temp_ge_95', 'sum'), 'Hours_Overnight_ge_80': ('overnight_ge_80', 'sum'), 'Hours_Overnight_ge_85': ('overnight_ge_85', 'sum'), 'Hours_Temp_ge_95': ('temp_ge_95', 'sum'), 'Hours_Temp_ge_100': ('temp_ge_100', 'sum'), 'Hours HI ge 100': ('hi_ge_100', 'sum'), 'Hours HI ge 105': ('hi_ge_105', 'sum'), 'Hours HI ge 108': ('hi_ge_108', 'sum'), 'Hours HI ge 113': ('hi_ge_113', 'sum'), 'Hours Dewpoint ge 70': ('dew_ge_70', 'sum'), 'Hours Dewpoint ge 75': ('dew_ge_75', 'sum'), 'Hours Dewpoint ge 80': ('dew_ge_80', 'sum'), 'Hourly_Temp_StdDev': ('temp_f', 'std')}).reset_index()

    df = df.set_index('datetime').sort_index()
    df = df[~df.index.duplicated(keep='last')]
    df['Heat_Index_Raw'] = calculate_nws_heat_index(df['temp_f'].values, df['RH'].values)
    df['Heat_Index'] = np.floor(df['Heat_Index_Raw'] + 0.5)
    df['WBGT_F'] = calculate_liljegren_wbgt_vectorized(df, cfg['lat'], cfg['lon']).rolling('15min').mean()
    df['Date'] = pd.to_datetime(df.index.date)

    daily = df.groupby('Date').agg(ASOS_Max_Temp=('temp_f', 'max'), Max_WBGT_raw=('WBGT_F', 'max')).reset_index()
    m_hi_rws = df.loc[df.groupby('Date')['Heat_Index'].idxmax().dropna()].copy()
    m_hi_rws['Date'], m_hi_rws['Time_of_Max_HI'] = pd.to_datetime(m_hi_rws.index.date), m_hi_rws.index.strftime('%H:%M')
    daily = pd.merge(daily, m_hi_rws[['Date', 'temp_f', 'dew_f', 'Heat_Index', 'RH', 'wind_kts', 'wind_dir', 'Time_of_Max_HI']], on='Date', how='left').rename(columns={'temp_f': 'Temp_at_Max_HI', 'dew_f': 'Dew_at_Max_HI', 'Heat_Index': 'Max HI', 'wind_kts': 'Wind_Spd_at_Max_HI', 'wind_dir': 'Wind_Dir_at_Max_HI'})
    daily['U_Wind'], daily['V_Wind'] = -daily['Wind_Spd_at_Max_HI'] * np.sin(np.radians(daily['Wind_Dir_at_Max_HI'])), -daily['Wind_Spd_at_Max_HI'] * np.cos(np.radians(daily['Wind_Dir_at_Max_HI']))
    daily['Station'], daily['County'] = sid, cfg['county']
    daily['Date'], daily_acis['Date'], d_agg['Date'] = pd.to_datetime(daily['Date']).dt.tz_localize(None).dt.normalize(), pd.to_datetime(daily_acis['Date']).dt.tz_localize(None).dt.normalize(), pd.to_datetime(d_agg['Date']).dt.tz_localize(None).dt.normalize()
    daily = pd.merge(pd.merge(daily, daily_acis, on='Date', how='left'), d_agg, on='Date', how='left')
    daily[['Hours_ge_75', 'Hours_ge_95']] = daily[['Hours_ge_75', 'Hours_ge_95']].fillna(0).astype(int)
    daily['Validated Max Temp'] = np.where(daily['Official_Max_Temp'].notna() & (daily['ASOS_Max_Temp'] > daily['Official_Max_Temp']), daily['Official_Max_Temp'], daily['ASOS_Max_Temp'])
    daily['Validated Min Temp'] = (pd.to_numeric(daily['Official_Min_Temp'], errors='coerce') if 'Official_Min_Temp' in daily.columns else pd.Series(np.nan, index=daily.index)).combine_first(pd.to_numeric(daily['ASOS Min Temp'], errors='coerce'))
    daily['Diurnal Temperature Range'] = daily['Validated Max Temp'] - daily['Validated Min Temp']
    daily['CDD Base65'], daily['CDD_Base75'], daily['HDD Base65'] = ((daily['Validated Max Temp'] + daily['Validated Min Temp']) / 2 - 65).clip(lower=0), ((daily['Validated Max Temp'] + daily['Validated Min Temp']) / 2 - 75).clip(lower=0), (65 - (daily['Validated Max Temp'] + daily['Validated Min Temp']) / 2).clip(lower=0)
    daily['Temp_at_Max_HI'] = np.where(daily['Temp_at_Max_HI'] > daily['Validated Max Temp'], daily['Validated Max Temp'], daily['Temp_at_Max_HI'])
    daily['Max_HI_Raw'] = calculate_nws_heat_index(daily['Temp_at_Max_HI'].values, daily['RH'].values)
    daily['Max HI'], daily['Max_WBGT'] = np.floor(daily['Max_HI_Raw'] + 0.5).astype(float), np.floor(daily['Max_WBGT_raw'] + 0.5).astype(float)
    daily[['ASOS_Max_Temp', 'ASOS Min Temp', 'Overnight Min Temp', 'Temp_at_Max_HI', 'Dew_at_Max_HI', 'Max Dewpoint', 'Mean_Dewpoint']] = daily[['ASOS_Max_Temp', 'ASOS Min Temp', 'Overnight Min Temp', 'Temp_at_Max_HI', 'Dew_at_Max_HI', 'Max Dewpoint', 'Mean_Dewpoint']].round(1)
    daily[['Diurnal Temperature Range', 'CDD Base65', 'CDD_Base75', 'HDD Base65', 'Hourly_Temp_StdDev']] = daily[['Diurnal Temperature Range', 'CDD Base65', 'CDD_Base75', 'HDD Base65', 'Hourly_Temp_StdDev']].round(2)
    wb_daily = pd.DataFrame({'Date': pd.to_datetime(df.index.date), 'Wet Bulb F': calculate_stull_wet_bulb_f(df['temp_f'].to_numpy(), df['RH'].to_numpy())}) if isinstance(df.index, pd.DatetimeIndex) else pd.DataFrame()
    if not wb_daily.empty:
        daily = pd.merge(daily, wb_daily.groupby('Date')['Wet Bulb F'].max().reset_index(), on='Date', how='left')
        daily['Wet Bulb F'] = daily['Wet Bulb F'].round(1)
    if climatology_df is not None and not climatology_df.empty and not climatology_df[climatology_df['Station'].eq(sid)].empty:
        clim = climatology_df[climatology_df['Station'].eq(sid)].copy()
        clim['Date_Key'] = clim['Date'].astype(str)
        daily['Date_Key'] = daily['Date'].dt.strftime('%d-%b')
        daily = daily.merge(clim[clim['Variable'].eq('Max Temp')][['Date_Key', 'Mean']].rename(columns={'Mean':'Normal_Max_Temp'}), on='Date_Key', how='left').merge(clim[clim['Variable'].eq('Min Temp')][['Date_Key', 'Mean']].rename(columns={'Mean':'Normal_Min_Temp'}), on='Date_Key', how='left').drop(columns=['Date_Key'])
        daily['Max Temp Departure'], daily['Min Temp Departure'] = daily['Validated Max Temp'] - daily['Normal_Max_Temp'], daily['Validated Min Temp'] - daily['Normal_Min_Temp']
        daily['Mean Temp Departure'] = (daily['Max Temp Departure'] + daily['Min Temp Departure']) / 2
        daily[['Max Temp Departure','Min Temp Departure','Mean Temp Departure']] = daily[['Max Temp Departure','Min Temp Departure','Mean Temp Departure']].round(1)

    hr_local = hr_local_mem.copy() if hr_local_mem is not None and not hr_local_mem.empty else pd.DataFrame()
    if hr_local.empty and cfg.get('heatrisk'):
        try: hr_local = pd.read_csv(cfg.get('heatrisk'))
        except: pass
    if not hr_local.empty:
        date_col = next((c for c in hr_local.columns if c.strip().lower() == 'date'), next((c for c in hr_local.columns if 'date' in str(c).lower()), None))
        hr_col = next((c for c in hr_local.columns if str(c).strip().lower() in ['heatrisk', 'heat risk', 'heat_risk', 'wpc_heatrisk', 'nws_heatrisk', 'heatrisk_level', 'heatrisk category']), next((c for c in hr_local.columns if 'heat' in str(c).lower() and 'risk' in str(c).lower() and 'flag' not in str(c).lower()), None))
        if date_col and hr_col:
            hr_local = hr_local.rename(columns={date_col: 'Date', hr_col: 'HeatRisk'})
            hr_local['Date'] = pd.to_datetime(hr_local['Date'], errors='coerce').dt.tz_localize(None).dt.normalize()
            hr_local = hr_local.dropna(subset=['Date', 'HeatRisk']).drop_duplicates(subset=['Date'])[['Date', 'HeatRisk']]
        else: hr_local = pd.DataFrame()

    hr_merged = pd.DataFrame(columns=['Date', 'HeatRisk'])
    if not hr_df.empty:
        hr_df_clean = hr_df.dropna(subset=['Date', 'HeatRisk']).drop_duplicates(subset=['Date']).copy()
        legacy_check = hr_df_clean['HeatRisk'].dropna()
        if not legacy_check.empty and ((legacy_check > 0) & (legacy_check < 1)).any():
            hr_df_clean['HeatRisk'] = pd.cut(hr_df_clean['HeatRisk'], bins=[-0.01, 0.05, 0.35, 0.65, 0.85, 1.05], labels=[0, 1, 2, 3, 4]).astype(float)
        hr_df_clean['Date'] = pd.to_datetime(hr_df_clean['Date']).dt.tz_localize(None).dt.normalize()
        hr_merged = hr_df_clean

    if not hr_local.empty:
        if hr_merged.empty: hr_merged = hr_local
        else:
            hr_merged = pd.merge(hr_merged, hr_local, on='Date', how='outer', suffixes=('_wpc', '_local'))
            hr_merged['HeatRisk'] = hr_merged['HeatRisk_local'].combine_first(hr_merged['HeatRisk_wpc'])
            hr_merged = hr_merged[['Date', 'HeatRisk']]
    if not hr_merged.empty: daily = pd.merge(daily, hr_merged, on='Date', how='left')
    else: daily['HeatRisk'] = np.nan

    daily['HeatRisk_Raw'] = daily['HeatRisk']
    daily['HeatRisk'] = pd.to_numeric(daily['HeatRisk'], errors='coerce').round(0).clip(0, 4)

    daily['Heat_Impact_Score'] = np.select([daily['Max HI'] < 80, daily['Max HI'] < 90, daily['Max HI'] < 103, daily['Max HI'] < 124], [0,1,2,3], default=4) + np.select([daily['Max_WBGT'] < 80, daily['Max_WBGT'] < 85, daily['Max_WBGT'] < 88, daily['Max_WBGT'] < 90], [0,1,2,3], default=4) + pd.to_numeric(daily['HeatRisk'], errors='coerce').fillna(0).clip(0, 4)
    if start_date is not None: daily = daily[daily['Date'] >= pd.Timestamp(start_date).normalize()].copy()
    return daily

# ==========================================
# 3. EXECUTION
# ==========================================
cur_yr = datetime.datetime.now().year
try:
    alert_cache = os.path.join(CACHE_DIR, "MLB_VTEC_alerts_v7.pkl")
    old_alerts = _read_pickle(alert_cache)
    alert_start = (pd.to_datetime(old_alerts['issued'], errors='coerce').max().date() - datetime.timedelta(days=RECENT_DAYS)) if not old_alerts.empty and 'issued' in old_alerts.columns else datetime.date(2005, 1, 1)
    alert_end = pd.Timestamp.now('America/New_York').date()
    response = session.get(f"https://mesonet.agron.iastate.edu/cgi-bin/request/gis/watchwarn.py?wfo=MLB&accept=csv&year1={alert_start.year}&month1={alert_start.month}&day1={alert_start.day}&year2={alert_end.year}&month2={alert_end.month}&day2={alert_end.day}", timeout=90)
    response.raise_for_status()
    fresh_alerts = pd.read_csv(io.StringIO(response.text), low_memory=False)

    if not old_alerts.empty and not fresh_alerts.empty:
        keys = [c for c in ['wfo','phenomena','significance','eventid','issued','expired','ugc', 'nws_ugc'] if c in old_alerts.columns and c in fresh_alerts.columns]
        df_alerts = pd.concat([old_alerts, fresh_alerts], ignore_index=True).drop_duplicates(subset=keys or None, keep='last')
    else:
        df_alerts = fresh_alerts if not fresh_alerts.empty else old_alerts
    if not df_alerts.empty: _save_pickle(df_alerts, alert_cache)

    target_phenomena = ['EH','HT','XH','FZ','HZ','FR','WC','EC','CW']
    master_alerts = df_alerts[df_alerts['phenomena'].isin(target_phenomena)].copy()

    ugc_col = 'nws_ugc' if 'nws_ugc' in master_alerts.columns else 'ugc'
    master_alerts = master_alerts.rename(columns={'issued':'utc_issue', 'expired':'utc_expire', ugc_col:'ugc'})

    c_map = {'041':'Volusia','141':'Volusia','241':'Volusia','044':'Lake','144':'Lake','045':'Orange','046':'Seminole','047':'Brevard','147':'Brevard','247':'Brevard','347':'Brevard','447':'Brevard','547':'Brevard','647':'Brevard','747':'Brevard','053':'Osceola','054':'Indian River','154':'Indian River','254':'Indian River','058':'Okeechobee','059':'St. Lucie','159':'St. Lucie','259':'St. Lucie','064':'Martin','164':'Martin','264':'Martin'}
    master_alerts['Counties'] = master_alerts['ugc'].astype(str).apply(lambda x: list(set([v for k,v in c_map.items() if k in x])))
    master_alerts = master_alerts.explode('Counties').rename(columns={'Counties':'County'}).dropna(subset=['County'])

    ph_map = {'EH':'Excessive Heat','HT':'Heat','XH':'Extreme Heat','FZ':'Freeze','HZ':'Hard Freeze','FR':'Frost','WC':'Wind Chill','EC':'Extreme Cold','CW':'Cold Weather'}
    sig_map = {'W':'Warning','Y':'Advisory','A':'Watch'}
    def map_alert(row):
        ph, sig = ph_map.get(row['phenomena'],'Unknown'), sig_map.get(row['significance'],'')
        if row['phenomena']=='HT' and row['significance']=='Y': return 'Heat Advisory'
        if row['phenomena']=='FR' and row['significance']=='Y': return 'Frost Advisory'
        return f"{ph} {sig}".strip()
    master_alerts['Actual_Alert'] = master_alerts.apply(map_alert, axis=1)
    master_alerts['start_dt'] = pd.to_datetime(master_alerts['utc_issue'], errors='coerce', utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    master_alerts['end_dt'] = pd.to_datetime(master_alerts['utc_expire'], errors='coerce', utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    def get_date_range(row):
        if pd.isna(row['start_dt']): return []
        return [d.strftime('%Y-%m-%d') for d in pd.date_range(row['start_dt'].date(), (row['end_dt'] if pd.notna(row['end_dt']) else row['start_dt']).date())]
    master_alerts['Date_Str'] = master_alerts.apply(get_date_range, axis=1)
    wfo_alerts = master_alerts.explode('Date_Str')[['Date_Str', 'Actual_Alert', 'County']].dropna().drop_duplicates()
except Exception as e:
    print(f"Alert fetch failed: {e}")
    wfo_alerts = pd.DataFrame(columns=['Date_Str','Actual_Alert','County'])

STATIONS = {
    "KMCO": {"county": "Orange", "lat": 28.4182, "lon": -81.3241, "raob": "KXMR", "buoy": "41009", "ghcn": "MCOthr", "heatrisk": "/content/drive/MyDrive/Public and Winter Weather/Extreme Heat/Observed HeatRisk/KMCO/KMCO HeatRisk (2005-2026).csv"},
    "KDAB": {"county": "Volusia", "lat": 29.1735, "lon": -81.0718, "raob": "KXMR", "buoy": "41009", "ghcn": "DABthr", "heatrisk": "/content/drive/MyDrive/Public and Winter Weather/Extreme Heat/Observed HeatRisk/KDAB/KDAB HeatRisk (2005-2026).csv"},
    "KSFB": {"county": "Seminole", "lat": 28.7795, "lon": -81.2436, "raob": "KXMR", "buoy": "41009", "ghcn": "USC00087982", "heatrisk": "/content/drive/MyDrive/Public and Winter Weather/Extreme Heat/Observed HeatRisk/Sanford/Sanford HeatRisk (2005-2026).csv"},
    "KISM": {"county": "Osceola", "lat": 28.2898, "lon": -81.4371, "raob": "KXMR", "buoy": "41009", "ghcn": "USC00084625", "heatrisk": "/content/drive/MyDrive/Public and Winter Weather/Extreme Heat/Observed HeatRisk/Kissimmiee/Kissimmee HeatRisk (2005-2026).csv"},
    "KLEE": {"county": "Lake", "lat": 28.8214, "lon": -81.8096, "raob": "KXMR", "buoy": "41009", "ghcn": "LEEthr", "heatrisk": "/content/drive/MyDrive/Public and Winter Weather/Extreme Heat/Observed HeatRisk/Clermont/Clermont HeatRisk (2005-2026).csv"},
    "KMLB": {"county": "Brevard", "lat": 28.0997, "lon": -80.6356, "raob": "KXMR", "buoy": "41009", "ghcn": "MLBthr", "heatrisk": "/content/drive/MyDrive/Public and Winter Weather/Extreme Heat/Observed HeatRisk/Titusville/Titusville HeatRisk (2005-2026).csv"},
    "KVRB": {"county": "Indian River", "lat": 27.6553, "lon": -80.4142, "raob": "KXMR", "buoy": "41068", "ghcn": "USW00012843", "heatrisk": "/content/drive/MyDrive/Public and Winter Weather/Extreme Heat/Observed HeatRisk/KVRB/KVRB HeatRisk (2005-2026).csv"},
    "KFPR": {"county": "St. Lucie", "lat": 27.4982, "lon": -80.3763, "raob": "KXMR", "buoy": "41068", "ghcn": "FPRthr", "heatrisk": "/content/drive/MyDrive/Public and Winter Weather/Extreme Heat/Observed HeatRisk/Fort Pierce/Fort Pierce HeatRisk (2005-2026).csv"},
    "KORL": {"county": "Orange", "lat": 28.5455, "lon": -81.3329, "raob": "KXMR", "buoy": "41009", "ghcn": "USW00012841", "heatrisk": ""}
}
NON_ASOS_STATIONS = {
    "CLRF1": {"county": "Lake", "ghcn": "CLRF1"}, "DELF1": {"county": "Volusia", "ghcn": "DELF1"}, "DIAF1": {"county": "Brevard", "ghcn": "DIAF1"}, "FPCF1": {"county": "St. Lucie", "ghcn": "FPCF1"}, "KENF1": {"county": "Osceola", "ghcn": "KENF1"}, "KSSF1": {"county": "Osceola", "ghcn": "KSSF1"}, "LSBF1": {"county": "Lake", "ghcn": "LSBF1"}, "MLBF1": {"county": "Brevard", "ghcn": "MLBF1"}, "NETF1": {"county": "Martin", "ghcn": "NETF1"}, "OKCF1": {"county": "Okeechobee", "ghcn": "OKCF1"}, "OKEF1": {"county": "Okeechobee", "ghcn": "OKEF1"}, "OKIF1": {"county": "Okeechobee", "ghcn": "OKIF1"}
}
ALL_STATIONS = {**STATIONS, **NON_ASOS_STATIONS}
all_station_data, station_update_starts, buoy_memory_cache = {}, {}, {}

climatology_df = cached_historical_run("clim_1991_2020.pkl", calculate_1991_2020_climatology, ALL_STATIONS)

def get_daily_summary(cache_name, func, *args, **kwargs):
    """Rebuild period-of-record summaries on every run.

    The underlying station observations are incrementally cached by their
    respective fetch functions. Reusing a prior summary here would prevent
    newly ingested observations from changing the published climate CSVs.
    Keep a dated summary cache for diagnostics/recovery, but never use it as
    a substitute for today's calculation.
    """
    path = os.path.join(CACHE_DIR, f"{TODAY_LOCAL.strftime('%Y%m%d')}_{cache_name}")
    print(f"⏳ Refreshing {cache_name} from the latest cached/updated station data...")

    try:
        res = func(*args, **kwargs)
    except Exception as exc:
        raise RuntimeError(
            f"Daily refresh failed for {cache_name}; refusing to publish stale statistics."
        ) from exc

    if res is None:
        raise RuntimeError(
            f"Daily refresh returned no result for {cache_name}; refusing to publish stale statistics."
        )

    # The heat-index/wind-chill routine returns a tuple of DataFrames.
    if isinstance(res, tuple):
        if not res or not any(isinstance(item, pd.DataFrame) and not item.empty for item in res):
            raise RuntimeError(
                f"Daily refresh produced no usable data for {cache_name}; refusing to publish stale statistics."
            )
    elif isinstance(res, pd.DataFrame) and res.empty:
        raise RuntimeError(
            f"Daily refresh produced an empty {cache_name}; refusing to publish stale statistics."
        )

    _save_pickle(res, path)
    print(f"    ✅ Refreshed {cache_name}")
    return res

frequencies_df = get_daily_summary("frequencies.pkl", fetch_fixed_freqs, ALL_STATIONS)
extremes_tuple = get_daily_summary("iem_extremes.pkl", fetch_iem_hi_wc_extremes, STATIONS, start_year=1952, end_year=cur_yr, min_samples=5)
hi_extremes_df, wc_extremes_df = extremes_tuple if extremes_tuple else (pd.DataFrame(), pd.DataFrame())

combined_stats_df = get_daily_summary("stats_asos.pkl", lambda: pd.concat([fetch_and_calc_fixed_thresholds(STATIONS, True), fetch_and_calc_fixed_thresholds(STATIONS, False)], ignore_index=True))
combined_non_asos_df = get_daily_summary("stats_non_asos.pkl", lambda: pd.concat([fetch_and_calc_fixed_thresholds(NON_ASOS_STATIONS, True), fetch_and_calc_fixed_thresholds(NON_ASOS_STATIONS, False)], ignore_index=True))

def get_recent_or_full_start(cache_filename, full_start_year=2005):
    return FAST_CUTOFF.year if os.path.exists(os.path.join(CACHE_DIR, cache_filename)) else full_start_year

hgt_500mb_data = fetch_iem_realtime_500mb_heights(get_recent_or_full_start(f"hgt_500mb_KXMR_{CACHE_VERSION}.pkl"), cur_yr)
mem_csv_data = backfill_wpc_archive_geotiffs(STATIONS, cur_yr)

for sid, cfg in STATIONS.items():
    print(f"\n[{sid}] Compiling incremental data...")
    daily_cache_path = os.path.join(CACHE_DIR, f"{sid}_daily_rollup_{CACHE_VERSION}.pkl")
    cached_daily = _read_pickle(daily_cache_path)
    has_recent_cache = False
    if cached_daily.empty:
        update_start = process_start = pd.Timestamp('2005-01-01')
    else:
        cached_daily['Date'] = pd.to_datetime(cached_daily['Date'], errors='coerce').dt.tz_localize(None).dt.normalize()
        if not {'ASOS Min Temp', 'Overnight Min Temp', 'Hours HI ge 100', 'Hours HI ge 105', 'Hours HI ge 108', 'Hours HI ge 113', 'Hours Dewpoint ge 70', 'Hours Dewpoint ge 75', 'Hours Dewpoint ge 80', 'Diurnal Temperature Range', 'Max Temp Departure', 'Min Temp Departure', 'Wet Bulb F', 'Heat Event Streak Days', 'Warm Night Streak Days'}.issubset(set(cached_daily.columns)):
            print(f"    ↻ Backfilling new dashboard metrics for {sid} from 2005 using cached raw data...")
            update_start = process_start = pd.Timestamp('2005-01-01')
        else:
            has_recent_cache = cached_daily['Date'].max() >= (TODAY_LOCAL - pd.Timedelta(days=1))
            if has_recent_cache:
                update_start = process_start = FAST_CUTOFF
            else:
                update_start = max(pd.Timestamp('2005-01-01'), cached_daily['Date'].max() - pd.Timedelta(days=OVERLAP_DAYS))
                process_start = max(pd.Timestamp('2005-01-01'), update_start - pd.Timedelta(days=1))

    station_update_starts[sid] = update_start
    soil_df = fetch_soil_moisture(cfg['lat'], cfg['lon'], 2005, cur_yr, station_id=sid)
    if cfg.get('buoy','41009') not in buoy_memory_cache: buoy_memory_cache[cfg.get('buoy','41009')] = fetch_ndbc_buoy_direct(2005, cur_yr, cfg.get('buoy','41009'))
    buoy_df = buoy_memory_cache[cfg.get('buoy','41009')].copy()
    hr_df = fetch_dynamic_wpc_heatrisk(cfg.get('ghcn',''), 2005, min(cur_yr - 1, 2025)) if min(cur_yr - 1, 2025) >= 2005 else pd.DataFrame(columns=['Date','HeatRisk'])
    daily_acis = incremental_acis_daily(sid, cfg, "acis_daily")
    raw_asos = fetch_cached_asos_data(sid, 2005, cur_yr)
    raw_asos['datetime'] = pd.to_datetime(raw_asos['datetime'], errors='coerce')
    asos_slice = raw_asos[raw_asos['datetime'] >= (FAST_CUTOFF - pd.Timedelta(days=1))] if has_recent_cache else raw_asos[raw_asos['datetime'] >= process_start]
    monthly_ceil = raw_asos.assign(_month=raw_asos['datetime'].dt.month).groupby('_month')['dew_f'].quantile(0.999).to_dict() if not has_recent_cache else None
    new_daily = apply_daily_rollups(cfg, asos_slice.copy(), daily_acis, sid, hr_df, hr_local_mem=mem_csv_data.get(sid, {}).get('df', pd.DataFrame()), start_date=update_start, monthly_dew_ceiling=monthly_ceil, climatology_df=climatology_df)
    for ext_df in [hgt_500mb_data, soil_df, buoy_df]:
        if not ext_df.empty: ext_df['Date'] = pd.to_datetime(ext_df['Date'], errors='coerce').dt.tz_localize(None).dt.normalize()
    new_daily['Date'] = pd.to_datetime(new_daily['Date'], errors='coerce').dt.tz_localize(None).dt.normalize()
    if not hgt_500mb_data.empty: new_daily = pd.merge(new_daily, hgt_500mb_data, on='Date', how='left')
    if not soil_df.empty: new_daily = pd.merge(new_daily, soil_df, on='Date', how='left')
    if not buoy_df.empty: new_daily = pd.merge(new_daily, buoy_df, on='Date', how='left')
    new_daily.columns = new_daily.columns.str.replace('_',' ')

    final_daily = new_daily if cached_daily.empty else pd.concat([cached_daily[cached_daily['Date'] < update_start].copy(), new_daily], ignore_index=True, sort=False)
    final_daily = final_daily.drop_duplicates(subset=['Date'], keep='last').sort_values('Date', ascending=False).reset_index(drop=True)

    # --- GLOBAL WWA CACHE OVERRIDE ---
    final_daily = final_daily.drop(columns=['Actual_Alert', 'Actual Alert'], errors='ignore')
    final_daily['Date_Str'] = final_daily['Date'].dt.strftime('%Y-%m-%d')
    c_alerts = wfo_alerts[wfo_alerts['County'] == cfg['county']].copy() if not wfo_alerts.empty else pd.DataFrame(columns=['Date_Str','Actual_Alert'])
    if not c_alerts.empty:
        c_alerts['Severity_Rank'] = c_alerts['Actual_Alert'].apply(lambda a: 3 if 'warning' in str(a).lower() else 2 if 'advisory' in str(a).lower() else 1 if 'watch' in str(a).lower() else 0)
        final_daily = pd.merge(final_daily, c_alerts.sort_values('Severity_Rank', ascending=False).groupby('Date_Str')['Actual_Alert'].apply(lambda x: ' | '.join(x.unique())).reset_index()[['Date_Str', 'Actual_Alert']], on='Date_Str', how='left')
    else: final_daily['Actual_Alert'] = ''
    final_daily['Actual_Alert'] = final_daily['Actual_Alert'].fillna('')
    final_daily = final_daily.drop(columns=['Date_Str'])
    # ---------------------------------

    def get_cold_alert(text):
        alerts = [a.strip() for a in str(text).split('|') if any(kw in a.lower() for kw in ['freeze', 'frost', 'cold', 'wind chill'])]
        return ' | '.join(alerts) if alerts else ''

    def get_heat_alert(text):
        alerts = [a.strip() for a in str(text).split('|') if 'heat' in a.lower()]
        return ' | '.join(alerts) if alerts else ''

    final_daily['Cold_Weather_Alert'] = final_daily['Actual_Alert'].apply(get_cold_alert)
    final_daily['Heat_Alert'] = final_daily['Actual_Alert'].apply(get_heat_alert)

    final_daily['Cold_Weather_Alert_Flag'] = (final_daily['Cold_Weather_Alert'] != '').astype(int)
    final_daily['Heat_Alert_Flag'] = (final_daily['Heat_Alert'] != '').astype(int)

    streak_work = final_daily.sort_values('Date').copy()
    heat_flag = (pd.to_numeric(streak_work['Validated Max Temp'], errors='coerce') >= 95) | (pd.to_numeric(streak_work['Max HI'], errors='coerce') >= 105)
    streak_work['Heat Event Day'] = heat_flag.fillna(False).astype(int)
    streak_work['Heat Event Streak Days'] = streak_work['Heat Event Day'].groupby((streak_work['Heat Event Day'].eq(0)).cumsum()).cumsum()
    streak_work['Warm Night Streak Days'] = (pd.to_numeric(streak_work['Validated Min Temp'], errors='coerce').ge(75).fillna(False).astype(int).groupby((~pd.to_numeric(streak_work['Validated Min Temp'], errors='coerce').ge(75).fillna(False)).cumsum()).cumsum())
    final_daily = streak_work.sort_values('Date', ascending=False).reset_index(drop=True)
    _save_pickle(final_daily, daily_cache_path)
    all_station_data[sid] = final_daily

regional_frames, annual_frames = [], []
recent_cutoff = TODAY_LOCAL - pd.Timedelta(days=max(OVERLAP_DAYS, RECENT_DAYS) + 2)

for _sid, _df in all_station_data.items():
    if _df.empty: continue
    _tmp = _df.copy()
    _tmp['Date'] = pd.to_datetime(_tmp['Date'], errors='coerce').dt.normalize()
    _tmp['Station'] = _sid
    for _req in ['Max Temp Departure','Min Temp Departure','Mean Temp Departure','Hours HI ge 100','Hours HI ge 105','Hours HI ge 108','Hours HI ge 113','Hours Dewpoint ge 70','Hours Dewpoint ge 75','Hours Dewpoint ge 80','Hourly Temp StdDev','CDD Base65','HDD Base65','Heat Event Streak Days','Warm Night Streak Days']:
        if _req not in _tmp.columns: _tmp[_req] = np.nan
    _tmp['Coastal_Inland_Group'] = 'Coastal' if _sid in {'KDAB','KMLB','KVRB','KFPR'} else 'Inland'
    regional_frames.append(_tmp[_tmp['Date'] >= recent_cutoff])
    annual_frames.append(_tmp)

regional_daily_df = pd.concat(regional_frames, ignore_index=True) if regional_frames else pd.DataFrame()
annual_base_df = pd.concat(annual_frames, ignore_index=True) if annual_frames else pd.DataFrame()

if not regional_daily_df.empty:
    for _c in ['Validated Max Temp','Validated Min Temp','Max HI','Max Dewpoint','Hours HI ge 100','Hours HI ge 105','Hours HI ge 108','Hours HI ge 113']:
        if _c not in regional_daily_df: regional_daily_df[_c] = np.nan
    regional_summary_df = regional_daily_df.groupby('Date').agg(Stations_Reporting=('Station','nunique'), Regional_Mean_Max_Temp=('Validated Max Temp','mean'), Regional_Mean_Min_Temp=('Validated Min Temp','mean'), Regional_Max_Temp=('Validated Max Temp','max'), Regional_Min_Temp=('Validated Min Temp','min'), Regional_Max_HI=('Max HI','max'), Regional_Mean_Max_Dewpoint=('Max Dewpoint','mean'), Stations_Max_ge_95=('Validated Max Temp',lambda x:(x>=95).sum()), Stations_Max_ge_100=('Validated Max Temp',lambda x:(x>=100).sum()), Stations_Low_ge_75=('Validated Min Temp',lambda x:(x>=75).sum()), Stations_HI_ge_108=('Max HI',lambda x:(x>=108).sum()), Regional_Hours_HI_ge_100=('Hours HI ge 100','mean'), Regional_Hours_HI_ge_105=('Hours HI ge 105','mean')).reset_index()
    regional_summary_df['Coastal_Mean_Max_Temp'] = regional_summary_df['Date'].map(regional_daily_df[regional_daily_df['Coastal_Inland_Group'].eq('Coastal')].groupby('Date')['Validated Max Temp'].mean())
    regional_summary_df['Inland_Mean_Max_Temp'] = regional_summary_df['Date'].map(regional_daily_df[regional_daily_df['Coastal_Inland_Group'].eq('Inland')].groupby('Date')['Validated Max Temp'].mean())
    regional_summary_df['Coastal_Inland_Max_Temp_Difference'] = regional_summary_df['Coastal_Mean_Max_Temp'] - regional_summary_df['Inland_Mean_Max_Temp']
    regional_summary_df = regional_summary_df.sort_values('Date',ascending=False)
else: regional_summary_df = pd.DataFrame()

if not annual_base_df.empty:
    annual_event_summary_df = annual_base_df.assign(Year=pd.to_datetime(annual_base_df['Date']).dt.year).groupby(['Station','Year']).agg(Days_Max_ge_95=('Validated Max Temp',lambda x:(x>=95).sum()), Days_Max_ge_100=('Validated Max Temp',lambda x:(x>=100).sum()), Warm_Nights_ge_75=('Validated Min Temp',lambda x:(x>=75).sum()), Warm_Nights_ge_80=('Validated Min Temp',lambda x:(x>=80).sum()), Days_HI_ge_108=('Max HI',lambda x:(x>=108).sum()), Total_Hours_HI_ge_100=('Hours HI ge 100','sum'), Total_Hours_HI_ge_105=('Hours HI ge 105','sum'), Total_Hours_HI_ge_108=('Hours HI ge 108','sum'), Mean_Max_Temp=('Validated Max Temp','mean'), Mean_Min_Temp=('Validated Min Temp','mean'), Mean_Max_HI=('Max HI','mean'), Mean_Max_Dewpoint=('Max Dewpoint','mean'), Mean_Dewpoint=('Mean Dewpoint','mean'), Mean_Hourly_Temp_StdDev=('Hourly Temp StdDev','mean'), Mean_Max_Temp_Departure=('Max Temp Departure','mean'), Days_Mean_Temp_5F_Above_Normal=('Mean Temp Departure',lambda x:(x>=5).sum()), Days_Mean_Temp_10F_Above_Normal=('Mean Temp Departure',lambda x:(x>=10).sum()), Total_CDD_Base65=('CDD Base65','sum'), Total_HDD_Base65=('HDD Base65','sum'), Total_Hours_Dewpoint_ge_70=('Hours Dewpoint ge 70','sum'), Total_Hours_Dewpoint_ge_75=('Hours Dewpoint ge 75','sum'), Total_Hours_Dewpoint_ge_80=('Hours Dewpoint ge 80','sum'), Max_Heat_Event_Streak=('Heat Event Streak Days','max'), Max_Warm_Night_Streak=('Warm Night Streak Days','max')).reset_index()
else: annual_event_summary_df = pd.DataFrame()

for df_ref in [combined_stats_df, combined_non_asos_df, climatology_df, frequencies_df, hi_extremes_df, wc_extremes_df]: df_ref.columns = df_ref.columns.str.replace('_', ' ')
for sid in all_station_data: all_station_data[sid].columns = all_station_data[sid].columns.str.replace('_', ' ')

# ==========================================
# 4. EXPORT CSVs (HEADLESS) & SYNC GOOGLE SHEETS (COLAB)
# ==========================================
print("\n============================================")
print("💾 Writing CSV outputs to ./outputs/...")

summary_exports = {
    "Max_Heat_Index_Extremes.csv": hi_extremes_df,
    "Min_Wind_Chill_Extremes.csv": wc_extremes_df,
    "Climate_Thresholds.csv": combined_stats_df,
    "Non_ASOS_Thresholds.csv": combined_non_asos_df,
    "Threshold_Frequencies.csv": frequencies_df,
    "Regional_Daily_Summary.csv": regional_summary_df,
    "Annual_Heat_Event_Comparison.csv": annual_event_summary_df,
}

for fname, df_out in summary_exports.items():
    if df_out is not None and not df_out.empty:
        df_out.to_csv(os.path.join(OUTPUT_DIR, fname), index=False)
        print(f"    ✅ Saved ./outputs/{fname}")

for sid, df_st in all_station_data.items():
    if df_st is not None and not df_st.empty:
        st_out = df_st.copy()
        st_out['Date'] = pd.to_datetime(st_out['Date']).dt.strftime('%Y-%m-%d')
        st_out.to_csv(os.path.join(OUTPUT_DIR, f"{sid}_daily.csv"), index=False)
        print(f"    ✅ Saved ./outputs/{sid}_daily.csv")

if IN_COLAB and gc_sheets is not None:
    print("\n🚀 Syncing with Google Sheets (Colab session)...")

    def upload_sheet(sheet_name, tab_name, dataframe, incremental=False):
        if dataframe is None or dataframe.empty: return
        for attempt in range(3):
            try:
                sh = gc_sheets.open(sheet_name)
                try: ws, created = sh.worksheet(tab_name), False
                except: ws, created = sh.add_worksheet(title=tab_name, rows=max(100, len(dataframe)+10), cols=max(10, len(dataframe.columns)+2)), True
                safe_df = dataframe.copy()
                if len(safe_df.select_dtypes(include=[np.number]).columns):
                    safe_df[safe_df.select_dtypes(include=[np.number]).columns] = safe_df[safe_df.select_dtypes(include=[np.number]).columns].round(0)

                safe_df = safe_df.astype(object).replace([np.inf,-np.inf],np.nan).fillna("")
                for col in safe_df.columns:
                    if pd.api.types.is_datetime64_any_dtype(dataframe[col]):
                        safe_df[col] = pd.to_datetime(dataframe[col]).dt.strftime('%Y-%m-%d %H:%M:%S')

                values = [safe_df.columns.tolist()] + safe_df.values.tolist()

                if not incremental or created:
                    ws.clear()
                    if ws.row_count < len(values) or ws.col_count < len(values[0]): ws.resize(rows=max(ws.row_count,len(values)), cols=max(ws.col_count,len(values[0])))
                    ws.update(range_name='A1', values=values, value_input_option='USER_ENTERED')
                else:
                    if ws.col_count < len(safe_df.columns): ws.resize(rows=ws.row_count, cols=len(safe_df.columns))
                    headers = ws.row_values(1)
                    existing_dates = ws.col_values(headers.index('Date') + 1 if 'Date' in headers else 1)
                    row_by_date = {}
                    for row_num, value in enumerate(existing_dates[1:], start=2):
                        try: row_by_date[pd.Timestamp(value).strftime('%Y-%m-%d')] = row_num
                        except: pass
                    update_ranges, append_values = [], []
                    for _, row in safe_df.iterrows():
                        date_value = pd.to_datetime(row.get('Date'), errors='coerce')
                        if pd.isna(date_value): continue
                        if row_by_date.get(date_value.strftime('%Y-%m-%d')): update_ranges.append({'range': f'A{row_by_date.get(date_value.strftime("%Y-%m-%d"))}', 'values': [row.tolist()]})
                        else: append_values.append(row.tolist())
                    if update_ranges: ws.batch_update(update_ranges, value_input_option='USER_ENTERED')
                    if append_values: ws.insert_rows(append_values, row=2, value_input_option='USER_ENTERED')
                print(f"    ✅ Synced '{tab_name}'" + (" (incremental rows)" if incremental and not created else " (Full Bulk Refresh)"))
                return
            except Exception as e:
                if attempt < 2: time.sleep(4)
                else: print(f"    ❌ Failed to sync '{tab_name}': {e}")

    upload_tasks = []
    master_doc = "KMCO Heat Impact Project Data"
    upload_tasks.append((master_doc, "Max_Heat_Index_Extremes", hi_extremes_df, False))
    upload_tasks.append((master_doc, "Min_Wind_Chill_Extremes", wc_extremes_df, False))
    upload_tasks.append((master_doc, "Climate_Thresholds", combined_stats_df, False))
    upload_tasks.append((master_doc, "Non_ASOS_Thresholds", combined_non_asos_df, False))
    upload_tasks.append((master_doc, "Threshold_Frequencies", frequencies_df, False))
    upload_tasks.append((master_doc, "Regional Daily Summary", regional_summary_df, False))
    upload_tasks.append((master_doc, "Annual Heat Event Comparison", annual_event_summary_df, False))

    for sid, df in all_station_data.items():
        upload_df = df.copy()
        upload_df['Date'] = pd.to_datetime(upload_df['Date']).dt.strftime('%Y-%m-%d')
        upload_tasks.append((master_doc, sid, upload_df, True))
        upload_tasks.append((f"{sid} Heat Impact Project Data" if sid != "KSFB" else "KSFB Heat Impact Project Data", "Main Data", upload_df, True))

    first_run_today = not os.path.exists(os.path.join(CACHE_DIR, f"{TODAY_LOCAL.strftime('%Y%m%d')}_frequencies.pkl.tmp"))

    for doc, tab, data, *opts in [task for task in upload_tasks if task[1] not in ["Max_Heat_Index_Extremes", "Min_Wind_Chill_Extremes", "Climate_Thresholds", "Non_ASOS_Thresholds", "Threshold_Frequencies"] or first_run_today]:
        upload_sheet(doc, tab, data, incremental=opts[0] if opts else False)
        time.sleep(0.25)

print("\n✅ RUN COMPLETE! CSV outputs saved to ./outputs/.")

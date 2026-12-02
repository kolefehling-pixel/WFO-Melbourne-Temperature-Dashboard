# ==========================================
# CELL 2: CHART & DASHBOARD GENERATION
# ==========================================
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
import re
import time
from scipy.stats import pearsonr
import gzip
import base64
import io
import json
import os
from pathlib import Path

# ==========================================
# GITHUB-ONLY INPUT CONFIGURATION
# ==========================================
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def _read_output_csv(filename):
    path = OUTPUT_DIR / filename
    if not path.exists():
        print(f"⚠️ Input not found: {path}")
        return pd.DataFrame()
    try:
        return pd.read_csv(path, low_memory=False)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()

all_station_data = {}
for daily_path in sorted(OUTPUT_DIR.glob("*_daily.csv")):
    station_id = daily_path.name[:-len("_daily.csv")]
    station_df = pd.read_csv(daily_path, low_memory=False)
    if "Date" in station_df.columns:
        station_df["Date"] = pd.to_datetime(station_df["Date"], errors="coerce")
    if not station_df.empty:
        all_station_data[station_id] = station_df

if not all_station_data:
    raise RuntimeError("No station daily CSV files were found in ./outputs. Run run_dashboard.py first.")

combined_stats_df = _read_output_csv("Climate_Thresholds.csv")
combined_non_asos_df = _read_output_csv("Non_ASOS_Thresholds.csv")
frequencies_df = _read_output_csv("Threshold_Frequencies.csv")
regional_summary_df = _read_output_csv("Regional_Daily_Summary.csv")
annual_event_summary_df = _read_output_csv("Annual_Heat_Event_Comparison.csv")
climatology_df = _read_output_csv("1991_2020_Climatology.csv")
hi_extremes_df = _read_output_csv("Max_Heat_Index_Extremes.csv")
wc_extremes_df = _read_output_csv("Min_Wind_Chill_Extremes.csv")

_alert_json_path = OUTPUT_DIR / "Master_WFO_Alerts.json"
if _alert_json_path.exists():
    try:
        with _alert_json_path.open("r", encoding="utf-8") as _f:
            _alert_records = json.load(_f)
        master_alerts = pd.DataFrame(_alert_records)
    except Exception as _alert_load_error:
        print(f"⚠️ Could not read WFO alert JSON: {_alert_load_error}")
        master_alerts = pd.DataFrame()
else:
    master_alerts = pd.DataFrame()

print(f"Loaded {len(all_station_data)} station daily datasets from ./outputs.")
# ==========================================

# --- HELPER 1: Column Alias Resolver ---
def get_col_data(df, candidates):
    for c in candidates:
        if c in df.columns and df[c].notna().any():
            return df[c]
    for c in candidates:
        if c in df.columns:
            return df[c]
    return None

# --- HELPER 2: STRICT ISOLATED HEATRISK PARSER ---
def parse_heatrisk(x):
    if pd.isna(x) or x is None: return np.nan
    try:
        v = float(x)
        if v < 0 or v > 4.0: return np.nan
        if 0 <= v <= 4: return float(round(v))
    except (ValueError, TypeError):
        pass

    s = str(x).strip().lower()
    if s in ['none', '0', '0.0']: return 0.0
    if s in ['nan', 'null', 'unknown', 'n/a', 'false', 'true', '']: return np.nan
    if any(k in s for k in ['extreme', 'magenta', 'purple']): return 4.0
    if any(k in s for k in ['major', 'red']): return 3.0
    if any(k in s for k in ['moderate', 'orange']): return 2.0
    if any(k in s for k in ['minor', 'yellow']): return 1.0
    if any(k in s for k in ['little', 'no risk', 'low']): return 0.0

    match = re.search(r'(?:level|cat|risk|category)\s*([0-4])', s)
    if match: return float(match.group(1))
    return np.nan

# --- HELPER 3: HIGH-WATER MARK COLUMN SELECTOR ---
def get_best_heatrisk_series(df):
    candidates = []
    for c in df.columns:
        cl = str(c).lower().strip()
        if ('heat' in cl and 'risk' in cl) or cl in ['hr', 'wpc hr', 'nws hr', 'daily hr', 'heat_risk', 'heatrisk']:
            if c not in candidates:
                candidates.append(c)

    for explicit in ['WPC_HeatRisk', 'NWS_HeatRisk', 'HeatRisk_Level', 'HeatRisk_Category', 'HeatRisk', 'Daily_HeatRisk']:
        if explicit in df.columns and explicit not in candidates:
            candidates.append(explicit)

    parsed_series = []
    for c in candidates:
        if df[c].dtype == bool or 'flag' in str(c).lower() or 'bool' in str(c).lower():
            continue
        s = df[c].apply(parse_heatrisk)
        if s.notna().any():
            parsed_series.append(s)

    if not parsed_series:
        return pd.Series([np.nan] * len(df), index=df.index)

    merged_df = pd.concat(parsed_series, axis=1)
    return merged_df.max(axis=1)

# --- HELPER 4: ALERT CLASSIFIER FOR CHART MARKERS & TOP HOVER ---
def build_station_alert_arrays(df, stn, local_alert_urls):
    alerts_col = get_col_data(df, ['Actual_Alert', 'Actual Alert', 'Alerts', 'Alert'])
    if alerts_col is None:
        alerts_col = pd.Series([''] * len(df))
    raw_alerts = alerts_col.fillna('').astype(str).values
    dates_str = df['Date'].dt.strftime('%Y-%m-%d').values

    n = len(df)
    chart_max_y = df[['Validated_Max_Temp', 'Max_HI', 'Max_WBGT']].max(axis=1).values
    min_temp_y = df['Official_Min_Temp'].values

    heat_y = {
        'heat_warn': np.full(n, np.nan),
        'heat_watch': np.full(n, np.nan),
        'heat_adv': np.full(n, np.nan),
    }
    cold_y = {
        'ext_cold_warn': np.full(n, np.nan),
        'ext_cold_watch': np.full(n, np.nan),
        'cold_adv': np.full(n, np.nan),
        'freeze_warn': np.full(n, np.nan),
        'freeze_watch': np.full(n, np.nan),
        'frost_adv': np.full(n, np.nan),
    }
    top_hover_y = np.full(n, np.nan)
    top_hover_text = np.full(n, '', dtype=object)

    for idx, (d, a) in enumerate(zip(dates_str, raw_alerts)):
        if not a:
            continue
        items = [item.strip() for item in a.split('|') if item.strip() not in ['', 'None', 'nan', 'null']]
        if not items:
            continue

        h_html, c_html = [], []
        active_heat_keys, active_cold_keys = [], []

        for item in items:
            il = item.lower()
            url = local_alert_urls.get(f"{stn}_{d}_{il}", "")
            display_html = f'<a href="{url}" target="_blank" style="color:inherit;">{item}</a>' if url else item

            # Heat products (Heat Advisory, Extreme/Excessive Heat Watch & Warning)
            if 'heat' in il and any(k in il for k in ['advisory', 'watch', 'warning', 'excessive', 'extreme']):
                h_html.append(display_html)
                if 'warning' in il and 'heat_warn' not in active_heat_keys:
                    active_heat_keys.append('heat_warn')
                elif 'watch' in il and 'heat_watch' not in active_heat_keys:
                    active_heat_keys.append('heat_watch')
                elif 'advisory' in il and 'heat_adv' not in active_heat_keys:
                    active_heat_keys.append('heat_adv')
            # Frost Advisory
            elif 'frost' in il and 'advisory' in il:
                c_html.append(display_html)
                if 'frost_adv' not in active_cold_keys: active_cold_keys.append('frost_adv')
            # Freeze / Hard Freeze Warnings & Watches
            elif 'freeze' in il:
                c_html.append(display_html)
                if 'warning' in il and 'freeze_warn' not in active_cold_keys:
                    active_cold_keys.append('freeze_warn')
                elif 'watch' in il and 'freeze_watch' not in active_cold_keys:
                    active_cold_keys.append('freeze_watch')
            # Cold Weather / Extreme Cold / Wind Chill Warnings, Watches, Advisories
            elif any(k in il for k in ['extreme cold', 'wind chill', 'cold weather']):
                c_html.append(display_html)
                if 'warning' in il and 'ext_cold_warn' not in active_cold_keys:
                    active_cold_keys.append('ext_cold_warn')
                elif 'watch' in il and 'ext_cold_watch' not in active_cold_keys:
                    active_cold_keys.append('ext_cold_watch')
                elif 'advisory' in il and 'cold_adv' not in active_cold_keys:
                    active_cold_keys.append('cold_adv')

        # Dynamically stack multiple heat icons above the daily max
        if active_heat_keys and pd.notna(chart_max_y[idx]):
            for offset_i, key in enumerate(active_heat_keys):
                heat_y[key][idx] = chart_max_y[idx] + (4 + offset_i * 3.5)

        # Dynamically stack multiple cold icons below the daily min
        if active_cold_keys and pd.notna(min_temp_y[idx]):
            for offset_i, key in enumerate(active_cold_keys):
                cold_y[key][idx] = min_temp_y[idx] - (4 + offset_i * 3.5)

        # Build top-of-hover-box alert header
        parts = []
        if h_html:
            parts.append('<span style="color:#8B008B;font-size:13px;">⚠️ <b>' + ' | '.join(h_html) + '</b></span>')
        if c_html:
            parts.append('<span style="color:#00BFFF;font-size:13px;">❄️ <b>' + ' | '.join(c_html) + '</b></span>')

        if parts:
            top_hover_text[idx] = '<br>'.join(parts)
            top_hover_y[idx] = chart_max_y[idx] + 4 if pd.notna(chart_max_y[idx]) else (min_temp_y[idx] if pd.notna(min_temp_y[idx]) else 70.0)

    return top_hover_y, top_hover_text, heat_y, cold_y
# -------------------------------------------

if not all_station_data:
    raise RuntimeError("No station data loaded. Run run_dashboard.py before create_dashboard.py.")
else:
    t0 = time.time()
    print("Generating Interactive Temperature Dashboard...")
    stations = list(all_station_data.keys())
    num_stations = len(stations)

    cat_labels = {0.0: 'Little/None', 1.0: 'Minor', 2.0: 'Moderate', 3.0: 'Major', 4.0: 'Extreme'}
    cat_colors = {0.0: '#008000', 1.0: '#FFD700', 2.0: '#FF8C00', 3.0: '#FF0000', 4.0: '#8B008B'}

    # Map county -> list of stations once for O(1) lookups
    county_to_stns = {}
    for stn in stations:
        if 'County' in all_station_data[stn].columns and not all_station_data[stn].empty:
            c_name = str(all_station_data[stn]['County'].iloc[0]).strip()
            county_to_stns.setdefault(c_name, []).append(stn)

    # ⚡ FAST DIRECT URL MAPPER: Vectorized zip instead of iterrows() ⚡
    wfo_alert_urls = {}
    local_alert_urls = {}

    if 'master_alerts' in globals() and isinstance(master_alerts, pd.DataFrame) and 'utc_issue' in master_alerts.columns:
        ma = master_alerts.copy()
        if 'Date_Str' in ma.columns and ma['Date_Str'].apply(lambda x: isinstance(x, list)).any():
            ma = ma.explode('Date_Str')

        dt_utc_series = pd.to_datetime(ma['utc_issue'], errors='coerce').dt.strftime('%Y%m%d%H%M')
        for d_str, a_name, county, dt_utc in zip(
            ma['Date_Str'].astype(str).str.strip().values,
            ma['Actual_Alert'].astype(str).str.strip().str.lower().values,
            ma['County'].astype(str).str.strip().values,
            dt_utc_series.values
        ):
            if not dt_utc or dt_utc == 'NaT':
                continue
            url = f"https://mesonet.agron.iastate.edu/wx/afos/p.php?pil=NPWMLB&e={dt_utc}"
            wfo_alert_urls[f"{d_str}_{a_name}"] = url
            for stn in county_to_stns.get(county, ()):
                local_alert_urls[f"{stn}_{d_str}_{a_name}"] = url

    # --- PROCESS TOTAL WFO ALERTS (WITH UNIQUE PRODUCT IDs) ---
    try:
        source_alerts = pd.DataFrame()
        if 'master_alerts' in globals() and isinstance(master_alerts, pd.DataFrame):
            if any(c in master_alerts.columns for c in ['utc_issue', 'issue_time', 'issuance_time', 'issued']):
                source_alerts = master_alerts.copy()
        if source_alerts.empty and 'wfo_alerts' in globals() and isinstance(wfo_alerts, pd.DataFrame):
            source_alerts = wfo_alerts.copy()

        if 'Actual_Alert' not in source_alerts.columns:
            source_alerts['Actual_Alert'] = ''

        if {'phenomena', 'significance', 'eventid'}.issubset(source_alerts.columns):
            yr_series = pd.to_datetime(source_alerts.get('utc_issue', source_alerts.get('Date_Str')), errors='coerce', utc=True).dt.year.fillna(0).astype(int).astype(str)
            source_alerts['Product_ID'] = (
                yr_series + "_" +
                source_alerts['phenomena'].astype(str) + "_" +
                source_alerts['significance'].astype(str) + "_" +
                source_alerts['eventid'].astype(str)
            )
        elif 'utc_issue' in source_alerts.columns:
            source_alerts['Product_ID'] = source_alerts['utc_issue'].astype(str) + "_" + source_alerts['Actual_Alert'].astype(str)
        else:
            source_alerts['Product_ID'] = source_alerts.index.astype(str) + "_" + source_alerts['Actual_Alert'].astype(str)

        issue_date_candidates = ['utc_issue', 'issue_time', 'issuance_time', 'issued', 'Date_Str', 'date_str', 'Date', 'date']
        issue_date_col = next((c for c in issue_date_candidates if c in source_alerts.columns), None)

        if issue_date_col is None:
            wfo_alerts_df = pd.DataFrame(columns=['Date_Str', 'Actual_Alert', 'Product_ID'])
        else:
            wfo_alerts_df = source_alerts[[issue_date_col, 'Actual_Alert', 'Product_ID']].copy()
            wfo_alerts_df = wfo_alerts_df.rename(columns={issue_date_col: 'Date_Str'})
            if wfo_alerts_df['Date_Str'].apply(lambda x: isinstance(x, list)).any():
                wfo_alerts_df = wfo_alerts_df.explode('Date_Str')
            wfo_alerts_df['Date_Str'] = pd.to_datetime(wfo_alerts_df['Date_Str'], errors='coerce', utc=True).dt.strftime('%Y-%m-%d')
            wfo_alerts_df['Actual_Alert'] = wfo_alerts_df['Actual_Alert'].fillna('').astype(str).str.strip()
            wfo_alerts_df = wfo_alerts_df[
                wfo_alerts_df['Date_Str'].notna() &
                wfo_alerts_df['Actual_Alert'].ne('') &
                ~wfo_alerts_df['Actual_Alert'].str.lower().isin(['none', 'nan', 'null'])
            ]
            wfo_alerts_df = wfo_alerts_df.drop_duplicates(subset=['Date_Str', 'Actual_Alert', 'Product_ID'])
            wfo_alerts_df = wfo_alerts_df.sort_values(['Date_Str', 'Actual_Alert'])

        wfo_alerts_js_str = json.dumps(wfo_alerts_df[['Date_Str', 'Actual_Alert', 'Product_ID']].to_dict(orient='records'))
    except Exception:
        wfo_alerts_df = pd.DataFrame(columns=['Date_Str', 'Actual_Alert', 'Product_ID'])
        wfo_alerts_js_str = "[]"

    # --- PROCESS LOCAL ZONE ALERTS (WITH UNIQUE PRODUCT IDs) ---
    local_alerts_dict = {stn: [] for stn in stations}
    if not source_alerts.empty and 'County' in source_alerts.columns:
        ma_local = source_alerts.copy()
        if 'Date_Str' in ma_local.columns and ma_local['Date_Str'].apply(lambda x: isinstance(x, list)).any():
            ma_local = ma_local.explode('Date_Str')
        elif 'utc_issue' in ma_local.columns:
            ma_local['Date_Str'] = pd.to_datetime(ma_local['utc_issue'], errors='coerce', utc=True).dt.strftime('%Y-%m-%d')

        ma_local['Date_Str'] = pd.to_datetime(ma_local['Date_Str'], errors='coerce').dt.strftime('%Y-%m-%d')
        ma_local['Actual_Alert'] = ma_local['Actual_Alert'].fillna('').astype(str).str.strip()
        ma_local = ma_local[
            ma_local['Date_Str'].notna() &
            ma_local['Actual_Alert'].ne('') &
            ~ma_local['Actual_Alert'].str.lower().isin(['none', 'nan', 'null'])
        ].drop_duplicates(subset=['County', 'Date_Str', 'Actual_Alert', 'Product_ID'])

        for stn in stations:
            if 'County' in all_station_data[stn].columns and not all_station_data[stn].empty:
                stn_county = str(all_station_data[stn]['County'].iloc[0]).strip()
                c_df = ma_local[ma_local['County'].astype(str).str.strip() == stn_county]
                local_alerts_dict[stn] = c_df[['Date_Str', 'Actual_Alert', 'Product_ID']].to_dict(orient='records')
    else:
        for stn in stations:
            df_stn = all_station_data[stn].copy()
            alert_cols = [c for c in df_stn.columns if 'alert' in c.lower() or 'hazard' in c.lower() or 'warning' in c.lower() or 'advisory' in c.lower()]
            fallback_alerts = ['Actual_Alert', 'Actual Alert', 'Local_Alert', 'Local Alert', 'Zone_Alert', 'Zone Alert', 'Alert', 'NWS_Alert', 'County_Alert', 'County Alert', 'Hazards', 'Hazard', 'NWS Hazards', 'WWA']
            stn_alert_series = get_col_data(df_stn, fallback_alerts + alert_cols)
            if stn_alert_series is not None:
                dates_stn = pd.to_datetime(df_stn['Date']).dt.strftime('%Y-%m-%d').values
                alerts_stn = stn_alert_series.fillna('').astype(str).values
                for d, a in zip(dates_stn, alerts_stn):
                    for item in str(a).split('|'):
                        item = item.strip()
                        if item and item.lower() not in ['none', 'nan', 'null']:
                            local_alerts_dict[stn].append({'Date_Str': d, 'Actual_Alert': item, 'Product_ID': f"{d}_{item.lower()}"})

    local_alerts_js_str = json.dumps(local_alerts_dict)

    # --- GLOBAL PREPROCESSING & ALIAS STANDARDIZATION ---
    for stn in stations:
        df = all_station_data[stn].copy()
        df['Date'] = pd.to_datetime(df['Date'])

        min_series = get_col_data(df, ['Official_Min_Temp', 'Official Min Temp', 'Min Temp', 'Min_Temp'])
        df['Official_Min_Temp'] = pd.to_numeric(min_series.astype(str).str.replace(r'[^\d.-]', '', regex=True), errors='coerce') if min_series is not None else np.nan

        temp_cols = [c for c in df.columns if 'max' in c.lower() and 'temp' in c.lower()]
        fallback_temps = ['Validated_Max_Temp', 'Validated Max Temp', 'Max Temp', 'Max_Temp', 'Maximum Temperature']
        max_series = get_col_data(df, fallback_temps + temp_cols)
        df['Validated_Max_Temp'] = pd.to_numeric(max_series.astype(str).str.replace(r'[^\d.-]', '', regex=True), errors='coerce') if max_series is not None else np.nan

        hi_cols = [c for c in df.columns if ('heat' in c.lower() and 'index' in c.lower()) or ('hi' in c.lower() and 'max' in c.lower())]
        fallback_hi = ['Max_HI', 'Max HI', 'MaxHI', 'Max Heat Index', 'Heat Index', 'Daily Max Heat Index', 'HeatIndex']
        hi_series = get_col_data(df, fallback_hi + hi_cols)
        df['Max_HI'] = pd.to_numeric(hi_series.astype(str).str.replace(r'[^\d.-]', '', regex=True), errors='coerce') if hi_series is not None else np.nan

        hr_series = get_best_heatrisk_series(df)
        df['HeatRisk_Num'] = hr_series
        df['HeatRisk'] = df['HeatRisk_Num']

        wbgt_series = get_col_data(df, ['Max_WBGT', 'Max WBGT', 'MaxWBGT', 'WBGT'])
        df['Max_WBGT'] = pd.to_numeric(wbgt_series.astype(str).str.replace(r'[^\d.-]', '', regex=True), errors='coerce') if wbgt_series is not None else np.nan

        hgt_series = get_col_data(df, ['HGT_500mb', 'HGT 500mb', '500mb HGT', '500mb_HGT', '500mb Height'])
        df['HGT_500mb'] = pd.to_numeric(hgt_series.astype(str).str.replace(r'[^\d.-]', '', regex=True), errors='coerce').round(0) if hgt_series is not None else np.nan

        wind_spd_series = get_col_data(df, ['Wind_Spd_kts', 'Wind Spd kts', 'Wind Spd at Max HI', 'Wind Speed'])
        df['Wind_Spd_kts'] = pd.to_numeric(wind_spd_series.astype(str).str.replace(r'[^\d.-]', '', regex=True), errors='coerce') if wind_spd_series is not None else np.nan

        wind_dir_series = get_col_data(df, ['Wind_Dir_deg', 'Wind Dir deg', 'Wind Dir at Max HI', 'Wind Direction'])
        df['Wind_Dir_deg'] = pd.to_numeric(wind_dir_series.astype(str).str.replace(r'[^\d.-]', '', regex=True), errors='coerce').round(0) if wind_dir_series is not None else np.nan

        dew_series = get_col_data(df, ['Dew_at_Max_HI', 'Dew at Max HI', 'Dew Point at Max HI', 'Dewpoint'])
        df['Dew_at_Max_HI'] = pd.to_numeric(dew_series.astype(str).str.replace(r'[^\d.-]', '', regex=True), errors='coerce') if dew_series is not None else np.nan

        time_hi_series = get_col_data(df, ['Time_of_Max_HI', 'Time of Max HI'])
        df['Time_of_Max_HI'] = time_hi_series if time_hi_series is not None else ''

        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols):
            df[numeric_cols] = df[numeric_cols].round(0)
        all_station_data[stn] = df.sort_values('Date', ascending=True)

    first_df = all_station_data[stations[0]]
    first_df['Year'] = pd.to_datetime(first_df['Date']).dt.year
    years = sorted(first_df['Year'].dropna().unique(), reverse=True)
    current_year = int(years[0]) if len(years) > 0 else pd.Timestamp.now().year

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.65, 0.35], specs=[[{"secondary_y": True}], [{"secondary_y": True}]]
    )

    heat_trace_specs = [
        ('heat_warn',  'Extreme Heat Warning', '#8B008B', 'diamond'),
        ('heat_watch', 'Extreme Heat Watch',   '#B22222', 'diamond-open'),
        ('heat_adv',   'Heat Advisory',        '#FF8C00', 'pentagon'),
    ]

    cold_trace_specs = [
        ('ext_cold_warn',  'Extreme Cold Warning',  '#000080', 'star'),
        ('ext_cold_watch', 'Extreme Cold Watch',    '#4682B4', 'star-open'),
        ('cold_adv',       'Cold Weather Advisory', '#00BFFF', 'triangle-down'),
        ('freeze_warn',    'Freeze Warning',        '#4B0082', 'diamond-cross'),
        ('freeze_watch',   'Freeze Watch',          '#008B8B', 'diamond-open'),
        ('frost_adv',      'Frost Advisory',        '#6495ED', 'hexagram'),
    ]

    # ⚡ PRE-COMPUTE ALL PER-STATION ARRAYS ONCE (reused by both traces and HeatRisk filter buttons)
    stn_cache = {}
    for i, stn in enumerate(stations):
        df = all_station_data[stn]
        vis = (i == 0)

        top_hover_y, top_hover_text, heat_y, cold_y = build_station_alert_arrays(df, stn, local_alert_urls)

        time_raw = df['Time_of_Max_HI'].fillna('').astype(str).values
        time_cust_str = np.where((time_raw != '') & (time_raw != 'nan'), ' (at ' + time_raw + ')', '')
        wind_custom_arr = [f" (from {int(w)}°)" if pd.notna(w) else "" for w in df['Wind_Dir_deg'].values]
        hr_num = df['HeatRisk_Num'].values
        hr_rounded = np.round(hr_num)

        hr_custom_data = [
            ["<b>No Data Available</b>", "rgba(0,0,0,0)"] if pd.isna(val)
            else [f"<b>Level {int(val)} ({cat_labels.get(float(val), 'Unknown')})</b>", cat_colors.get(float(val), '#888888')]
            for val in hr_rounded
        ]

        stn_cache[stn] = {
            'dates': df['Date'].values,
            'min_temp': df['Official_Min_Temp'].values,
            'max_temp': df['Validated_Max_Temp'].values,
            'max_hi': df['Max_HI'].values,
            'max_wbgt': df['Max_WBGT'].values,
            'hgt': df['HGT_500mb'].values,
            'wind_spd': df['Wind_Spd_kts'].values,
            'dew': df['Dew_at_Max_HI'].values,
            'hr_rounded': hr_rounded,
            'top_hover_y': top_hover_y,
            'top_hover_text': top_hover_text,
            'heat_y': heat_y,
            'cold_y': cold_y,
            'time_cust': time_cust_str,
            'wind_cust': wind_custom_arr,
            'hr_cust': hr_custom_data,
            'none_arr': [None] * len(df),
            'nan_arr': np.full(len(df), np.nan),
            'two_arr': np.full(len(df), 2.0),
        }

        # TRACE 0: TOP-OF-HOVER-BOX ALERT HEADER (Row 1)
        fig.add_trace(go.Scatter(
            x=df['Date'], y=top_hover_y, mode='markers',
            marker=dict(size=0.0001, color='rgba(0,0,0,0)', opacity=0),
            name='', showlegend=False, visible=vis,
            customdata=top_hover_text,
            hovertemplate="%{customdata}<extra></extra>"
        ), row=1, col=1, secondary_y=False)

        # TRACES 1-3: Separate Icon Traces for Each Heat Product
        for key, label, color, symbol in heat_trace_specs:
            line_cfg = dict(width=1.8, color=color) if 'open' in symbol else dict(width=1, color='white')
            fig.add_trace(go.Scatter(
                x=df['Date'], y=heat_y[key], mode='markers', name=label,
                marker=dict(color=color, symbol=symbol, size=10, line=line_cfg),
                visible=vis, showlegend=True, legendrank=1, hoverinfo="skip"
            ), row=1, col=1, secondary_y=False)

        # TRACES 4-9: Separate Icon Traces for Each Cold Weather / Frost / Freeze Product
        for key, label, color, symbol in cold_trace_specs:
            line_cfg = dict(width=1.8, color=color) if 'open' in symbol else dict(width=1, color='white')
            fig.add_trace(go.Scatter(
                x=df['Date'], y=cold_y[key], mode='markers', name=label,
                marker=dict(color=color, symbol=symbol, size=10, line=line_cfg),
                visible=vis, showlegend=True, legendrank=2, hoverinfo="skip"
            ), row=1, col=1, secondary_y=False)

        # TRACE 10: Min Temp (stores Dew_at_Max_HI in customdata for summary box)
        fig.add_trace(go.Scatter(
            x=df['Date'], y=df['Official_Min_Temp'], mode='lines+markers', name=f'{stn} Min Temp',
            line=dict(color='#1E90FF', width=2), marker=dict(symbol='square', size=4),
            visible=vis, customdata=df['Dew_at_Max_HI'].values, showlegend=True, legendrank=4,
            hovertemplate="Min Temp: <b>%{y}°F</b><extra></extra>"
        ), row=1, col=1, secondary_y=False)

        # TRACE 11: Max Temp
        fig.add_trace(go.Scatter(
            x=df['Date'], y=df['Validated_Max_Temp'], mode='lines+markers', name=f'{stn} Max Temp',
            line=dict(color='#FA8072', width=2), marker=dict(symbol='triangle-up', size=5),
            visible=vis, showlegend=True, legendrank=3,
            hovertemplate="Max Temp: <b>%{y}°F</b><extra></extra>"
        ), row=1, col=1, secondary_y=False)

        # TRACE 12: Max Heat Index
        fig.add_trace(go.Scatter(
            x=df['Date'], y=df['Max_HI'], mode='lines+markers', name=f'{stn} Max Heat Index',
            line=dict(color='#FF0000', width=2), marker=dict(symbol='circle', size=6, line=dict(width=0.5, color='black')),
            visible=vis, customdata=time_cust_str, showlegend=True, legendrank=5,
            hovertemplate="Max Heat Index: <b>%{y}°F</b>%{customdata}<extra></extra>"
        ), row=1, col=1, secondary_y=False)

        # TRACE 13: Maximum WBGT
        fig.add_trace(go.Scatter(
            x=df['Date'], y=df['Max_WBGT'], mode='lines+markers', name=f'{stn} Maximum WBGT',
            line=dict(color='#000080', width=2), marker=dict(symbol='diamond', size=5, line=dict(width=0.5, color='black')),
            visible=vis, showlegend=True, legendrank=6,
            hovertemplate="Maximum WBGT: <b>%{y}°F</b><extra></extra>"
        ), row=1, col=1, secondary_y=False)

        # TRACE 14: 500mb Height
        fig.add_trace(go.Scatter(
            x=df['Date'], y=df['HGT_500mb'], mode='lines', name=f'{stn} 500mb Height',
            line=dict(color='#8A2BE2', width=2, dash='dot'),
            visible=vis, showlegend=True, legendrank=8,
            hovertemplate="500mb Height: <b>%{y:.0f} m</b><extra></extra>"
        ), row=2, col=1, secondary_y=True)

        # TRACE 15: Observed Wind (aligned centered marker)
        fig.add_trace(go.Scatter(
            x=df['Date'], y=df['Wind_Spd_kts'], mode='markers', name=f'{stn} Observed Wind (kts)',
            marker=dict(symbol='triangle-up', size=6, color='#2E8B57', line=dict(width=0.5, color='black')),
            visible=vis, customdata=wind_custom_arr, showlegend=True, legendrank=7,
            hovertemplate="Observed Wind: <b>%{y} kts</b>%{customdata}<extra></extra>"
        ), row=1, col=1, secondary_y=True)

        # TRACES 16-20: HeatRisk Bars
        levels = [(0.0, '#008000', 'Little/None'), (1.0, '#FFD700', 'Minor'), (2.0, '#FF8C00', 'Moderate'), (3.0, '#FF0000', 'Major'), (4.0, '#8B008B', 'Extreme')]
        for lvl, color, name in levels:
            plot_height = lvl if lvl > 0 else 0.15
            y_vals = np.where(hr_rounded == lvl, plot_height, np.nan)
            fig.add_trace(go.Bar(
                x=df['Date'], y=y_vals, name=f'{stn} HeatRisk: {name}', marker_color=color,
                visible=vis, showlegend=True, legendrank=9, hoverinfo='skip'
            ), row=2, col=1, secondary_y=False)

        # TRACE 21: HeatRisk Hover Line
        fig.add_trace(go.Scatter(
            x=df['Date'], y=stn_cache[stn]['two_arr'], mode='markers', marker=dict(size=0.0001, color='rgba(0,0,0,0)', opacity=0),
            name=f'{stn} HeatRisk', showlegend=False, customdata=hr_custom_data,
            hovertemplate="HeatRisk: <span style='color:%{customdata[1]}; font-size:16px;'>■</span> %{customdata[0]}<extra></extra>",
            visible=vis
        ), row=2, col=1, secondary_y=False)

    # Build Menus
    stn_btns_main = []
    traces_per_stn = 22
    for i, stn in enumerate(stations):
        v_m = [False] * (traces_per_stn * len(stations))
        for k in range(traces_per_stn): v_m[traces_per_stn * i + k] = True
        stn_btns_main.append(dict(label=stn, method="update", args=[{"visible": v_m}]))

    year_buttons = [dict(label=f"Year: {current_year}", method="relayout", args=[{"xaxis.range": [f"{current_year}-01-01", f"{current_year}-12-31"], "xaxis.autorange": False}])]
    for y in years:
        if int(y) != current_year:
            year_buttons.append(dict(label=f"Year: {int(y)}", method="relayout", args=[{"xaxis.range": [f"{int(y)}-01-01", f"{int(y)}-12-31"], "xaxis.autorange": False}]))
    year_buttons.extend([
        dict(label="Last 5 Years", method="relayout", args=[{"xaxis.range": [f"{current_year-4}-01-01", f"{current_year}-12-31"], "xaxis.autorange": False}]),
        dict(label="Last 10 Years", method="relayout", args=[{"xaxis.range": [f"{current_year-9}-01-01", f"{current_year}-12-31"], "xaxis.autorange": False}]),
        dict(label="All Years", method="relayout", args=[{"xaxis.autorange": True}])
    ])

    hr_buttons = []
    filter_options = [
        ("All HeatRisks", [0.0, 1.0, 2.0, 3.0, 4.0]), ("HeatRisk 0", [0.0]), ("HeatRisk 1", [1.0]), ("HeatRisk 2", [2.0]),
        ("HeatRisk 3", [3.0]), ("HeatRisk 4", [4.0]), ("HeatRisk 2+ (Mod-Ext)", [2.0, 3.0, 4.0]), ("HeatRisk 3+ (Maj-Ext)", [3.0, 4.0])
    ]

    for label_text, target_vals in filter_options:
        y_arrays = []
        is_all = (len(target_vals) == 5)
        for stn in stations:
            c = stn_cache[stn]
            mask = np.isin(c['hr_rounded'], target_vals)

            # 0: Top hover alert header
            y_arrays.append(c['top_hover_y'] if is_all else np.where(mask, c['top_hover_y'], np.nan))
            # 1-3: Heat markers
            for key, _, _, _ in heat_trace_specs:
                y_arrays.append(c['heat_y'][key] if is_all else np.where(mask, c['heat_y'][key], np.nan))
            # 4-9: Cold markers
            for key, _, _, _ in cold_trace_specs:
                y_arrays.append(c['cold_y'][key] if is_all else np.where(mask, c['cold_y'][key], np.nan))
            # 10-11: Min & Max Temp (always visible)
            y_arrays.append(c['min_temp'])
            y_arrays.append(c['max_temp'])
            # 12-15: Max HI, Max WBGT, 500mb Height, Observed Wind
            y_arrays.append(c['max_hi'] if is_all else np.where(mask, c['max_hi'], np.nan))
            y_arrays.append(c['max_wbgt'] if is_all else np.where(mask, c['max_wbgt'], np.nan))
            y_arrays.append(c['hgt'] if is_all else np.where(mask, c['hgt'], np.nan))
            y_arrays.append(c['wind_spd'] if is_all else np.where(mask, c['wind_spd'], np.nan))
            # 16-20: HeatRisk Bars
            for lvl in [0.0, 1.0, 2.0, 3.0, 4.0]:
                y_arrays.append(np.where(mask & (c['hr_rounded'] == lvl), lvl if lvl > 0 else 0.15, np.nan) if lvl in target_vals else c['nan_arr'])
            # 21: HeatRisk Hover Line
            y_arrays.append(c['two_arr'] if is_all else np.where(mask, 2.0, np.nan))

        # Only update `y` (x and customdata never change!), which is both faster and much smaller
        hr_buttons.append(dict(label=label_text, method="update", args=[{"y": y_arrays}]))

    fig.update_layout(
        height=850, barmode='stack', title=dict(text="<b>Daily Temperature Metrics & Observed Winds</b>", y=0.97, x=0.10, xanchor='left', yanchor='top'),
        hovermode="x unified", hoverlabel=dict(align="left"), hoverdistance=-1, spikedistance=-1, margin=dict(t=180, r=60, b=40, l=40),
        legend=dict(itemsizing="constant", itemwidth=45, tracegroupgap=6, font=dict(size=11.5)),
        updatemenus=[
            dict(active=0, buttons=stn_btns_main, x=0.0, xanchor="left", y=1.18, yanchor="top", direction="down", bgcolor="#E6E6FA"),
            dict(active=0, buttons=year_buttons, x=0.35, xanchor="left", y=1.18, yanchor="top", direction="down", bgcolor="#F0F8FF"),
            dict(active=0, buttons=hr_buttons, x=0.70, xanchor="left", y=1.18, yanchor="top", direction="down", bgcolor="#FFF0F5")
        ]
    )

    fig.update_yaxes(title_text="Temperature / HI / WBGT (°F)", autorange=True, fixedrange=False, row=1, col=1, secondary_y=False)
    fig.update_yaxes(title_text="Wind Speed (kts)", range=[0, 40], showgrid=False, row=1, col=1, secondary_y=True)
    fig.update_yaxes(title_text="HeatRisk Level", tickmode='linear', tick0=0, dtick=1, range=[-0.2, 4.5], row=2, col=1, secondary_y=False)
    fig.update_yaxes(title_text="500mb Height (m)", showgrid=False, row=2, col=1, secondary_y=True)
    fig.update_xaxes(range=[f"{current_year}-01-01", f"{current_year}-12-31"], autorange=False)
    fig.update_xaxes(rangeslider=dict(visible=True, thickness=0.1), row=2, col=1)

    m_html = fig.to_html(full_html=False, include_plotlyjs='cdn', div_id='my_plotly_chart', config={'displaylogo': False})

    # ---------------------------------------------------------
    # PART 2: DYNAMICALLY SORTED CORRELATION MATRIX
    # ---------------------------------------------------------
    preds_base = ['HGT 500mb', 'Soil Moisture', 'Buoy SST', 'Southerly Wind', 'Westerly Wind', 'Southwesterly Wind', 'Southeasterly Wind', 'Northerly Wind', 'Easterly Wind', 'Northeasterly Wind', 'Northwesterly Wind', 'Wind le 5kts', 'Wind ge 5kts', 'Wind ge 10kts', 'Wind ge 15kts', 'Wind ge 20kts']
    tgts = ['Validated Max Temp', 'Max HI', 'Max WBGT', 'Hours ge 75', 'HeatRisk']

    stn_matrices, pred_influence, valid_counts = {}, {p: 0.0 for p in preds_base}, {p: 0 for p in preds_base}

    for stn in stations:
        df = all_station_data[stn].copy()
        df['U Wind'], df['V Wind'], wind_spd = pd.to_numeric(df.get('U Wind', np.nan), errors='coerce'), pd.to_numeric(df.get('V Wind', np.nan), errors='coerce'), pd.to_numeric(df.get('Wind_Spd_kts', np.nan), errors='coerce')

        df['Westerly Wind'], df['Southerly Wind'], df['Easterly Wind'], df['Northerly Wind'] = df['U Wind'], df['V Wind'], -df['U Wind'], -df['V Wind']
        df['Southwesterly Wind'], df['Northwesterly Wind'] = (df['U Wind'] + df['V Wind']) / np.sqrt(2), (df['U Wind'] - df['V Wind']) / np.sqrt(2)
        df['Southeasterly Wind'], df['Northeasterly Wind'] = (-df['U Wind'] + df['V Wind']) / np.sqrt(2), (-df['U Wind'] - df['V Wind']) / np.sqrt(2)

        df['Wind le 5kts'] = np.where(wind_spd.notna(), (wind_spd <= 5).astype(float), np.nan)
        df['Wind ge 5kts'] = np.where(wind_spd.notna(), (wind_spd >= 5).astype(float), np.nan)
        df['Wind ge 10kts'] = np.where(wind_spd.notna(), (wind_spd >= 10).astype(float), np.nan)
        df['Wind ge 15kts'] = np.where(wind_spd.notna(), (wind_spd >= 15).astype(float), np.nan)
        df['Wind ge 20kts'] = np.where(wind_spd.notna(), (wind_spd >= 20).astype(float), np.nan)

        df['HeatRisk'] = np.nan_to_num(df.get('HeatRisk_Num', np.nan), nan=0)
        for col in tgts + preds_base: df[col] = pd.to_numeric(df.get(col, np.nan), errors='coerce')

        c_vals, p_vals = np.zeros((len(tgts), len(preds_base))), np.zeros((len(tgts), len(preds_base)))

        for r, t in enumerate(tgts):
            for c, p in enumerate(preds_base):
                v = df[[t, p]].dropna()
                if len(v) > 20 and v[t].nunique() > 1 and v[p].nunique() > 1:
                    corr, pv = pearsonr(v[t], v[p])
                    if not np.isnan(corr):
                        c_vals[r, c], p_vals[r, c] = corr, pv
                        pred_influence[p] += abs(corr); valid_counts[p] += 1
                else:
                    c_vals[r, c], p_vals[r, c] = 0.0, 1.0

        stn_matrices[stn] = (c_vals, p_vals)

    for p in preds_base:
        if valid_counts[p] > 0: pred_influence[p] /= valid_counts[p]

    sorted_indices = sorted(range(len(preds_base)), key=lambda i: pred_influence[preds_base[i]], reverse=True)
    preds_sorted = [preds_base[i] for i in sorted_indices]
    p_names_sorted = [f"<b>{p}</b>" for p in preds_sorted]

    p_fig = go.Figure()
    for i, stn in enumerate(stations):
        c_orig, p_orig = stn_matrices[stn]
        c_sorted, p_sorted = c_orig[:, sorted_indices], p_orig[:, sorted_indices]
        t_mat = [[f"<b>r:{c:.2f}<br>p:{pv:.3f}</b>" for c, pv in zip(crow, prow)] for crow, prow in zip(c_sorted, p_sorted)]

        p_fig.add_trace(go.Heatmap(
            z=c_sorted, x=p_names_sorted, y=[f"<b>{t}</b>" for t in tgts], colorscale='RdBu_r', zmin=-1, zmax=1,
            text=t_mat, texttemplate="%{text}", textfont={"size": 10}, xgap=2, ygap=2, visible=(i==0),
            hovertemplate="Driver: %{x}<br>Metric: %{y}<br><br>%{text}<extra></extra>"
        ))

    stn_btns_p = []
    for i, stn in enumerate(stations):
        v_p = [False]*len(stations); v_p[i] = True
        stn_btns_p.append(dict(label=stn, method="update", args=[{"visible": v_p}, {}]))

    p_fig.update_layout(width=2600, height=700, margin=dict(t=60, b=100, l=220, r=30), xaxis=dict(tickangle=-25, tickfont=dict(size=11)), yaxis=dict(tickfont=dict(size=12)), updatemenus=[dict(active=0, buttons=stn_btns_p, x=0.0, y=1.12, direction="down", bgcolor="#FFE4E1")])
    p_html = p_fig.to_html(full_html=False, include_plotlyjs=False, div_id='pm', config={'displaylogo': False})

    annual_event_local = globals().get('annual_event_summary_df', pd.DataFrame())
    annual_event_html = "<p class='feature-note'>Annual heat-event data are not available. Run the updated Cell 1 before generating this dashboard.</p>"

    if isinstance(annual_event_local, pd.DataFrame) and not annual_event_local.empty:
        a_df = annual_event_local.copy()
        numeric_cols = a_df.select_dtypes(include=[np.number]).columns
        a_df[numeric_cols] = a_df[numeric_cols].round(0)
        a_df = a_df.sort_values(['Year','Station'], ascending=[False, True])
        annual_header_names = {
            'Year':'Year', 'Days_Max_ge_95':'Days High ≥95°F', 'Days_Max_ge_100':'Days High ≥100°F', 'Warm_Nights_ge_75':'Warm Nights (Low ≥75°F)',
            'Warm_Nights_ge_80':'Very Warm Nights (Low ≥80°F)', 'Days_HI_ge_108':'Days Max HI ≥108°F', 'Total_Hours_HI_ge_100':'Hours HI ≥100°F', 'Total_Hours_HI_ge_105':'Hours HI ≥105°F',
            'Total_Hours_HI_ge_108':'Hours HI ≥108°F', 'Mean_Max_Temp':'Mean High (°F)', 'Mean_Min_Temp':'Mean Low (°F)', 'Mean_Max_HI':'Mean Maximum HI (°F)',
            'Mean_Max_Dewpoint':'Mean Maximum Dewpoint (°F)', 'Mean_Dewpoint':'Mean Dewpoint (°F)', 'Mean_Hourly_Temp_StdDev':'Mean Hourly Temp Std Dev (°F)',
            'Mean_Max_Temp_Departure':'Mean High Temp Departure (°F)', 'Days_Mean_Temp_5F_Above_Normal':'Days Mean Temp ≥5°F Above Normal', 'Days_Mean_Temp_10F_Above_Normal':'Days Mean Temp ≥10°F Above Normal',
            'Total_CDD_Base65':'Cooling Degree Days (Base 65°F)', 'Total_HDD_Base65':'Heating Degree Days (Base 65°F)', 'Total_Hours_Dewpoint_ge_70':'Hours Dewpoint ≥70°F',
            'Total_Hours_Dewpoint_ge_75':'Hours Dewpoint ≥75°F', 'Total_Hours_Dewpoint_ge_80':'Hours Dewpoint ≥80°F', 'Max_Heat_Event_Streak':'Longest Heat-Event Streak (days)', 'Max_Warm_Night_Streak':'Longest Warm-Night Streak (days)'
        }

        stns = a_df['Station'].unique()
        annual_tabs_html = '<div class="sub-tabs">' + ''.join([f'<button class="sub-tab-link annual-tab-link{" active" if i == 0 else ""}" onclick="openSubTab(event, \'annual-tab\', \'annual-data-{stn_id}\')">{stn_id}</button>' for i, stn_id in enumerate(stns)]) + '</div>'
        for i, stn_id in enumerate(stns):
            annual_tabs_html += f'<div id="annual-data-{stn_id}" class="sub-tab-content annual-tab-content" style="display:{"block" if i == 0 else "none"};">' + a_df[a_df['Station'] == stn_id].drop(columns=['Station'], errors='ignore').rename(columns=annual_header_names).to_html(index=False, classes='data-table sortable-table', na_rep='—', border=0).replace('border="0"', '') + '</div>'
        annual_event_html = annual_tabs_html

    # ---------------------------------------------------------
    # PART 3: HTML NESTED TABS GENERATOR (Climate Thresholds)
    # ---------------------------------------------------------
    def generate_nested_tabs(df_name, group_id, is_freq=False, is_clim=False):
        if df_name not in globals() or not isinstance(globals()[df_name], pd.DataFrame) or globals()[df_name].empty:
            return f"<p style='color:#e74c3c;'><i>Data for {df_name} not available. Run Cell 1 to generate this data.</i></p>"

        df = globals()[df_name].copy()
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols): df[numeric_cols] = df[numeric_cols].round(0)

        if is_freq:
            for col in df.columns:
                if '(%)' in col: df[col] = df[col].apply(lambda x: f"{int(round(float(str(x).replace('%',''))))}%" if pd.notnull(x) and '%' in str(x) else x)

        if 'Station' not in df.columns: return df.to_html(index=False, classes="data-table", na_rep="", border=0).replace('border="0"', '')
        stns = df['Station'].unique()
        html = '<div class="sub-tabs">' + ''.join([f'<button class="sub-tab-link {group_id}-link{" active" if i == 0 else ""}" onclick="openSubTab(event, \'{group_id}\', \'{group_id}-{s}\')">{s}</button>' for i, s in enumerate(stns)]) + '</div>'

        for i, s in enumerate(stns):
            html += f'<div id="{group_id}-{s}" class="sub-tab-content {group_id}-content" style="display: {"block" if i == 0 else "none"};">'
            stn_df = df[df['Station'] == s].drop(columns=['Station', 'County'], errors='ignore')

            if is_clim and 'Variable' in stn_df.columns:
                for var in stn_df['Variable'].unique():
                    var_df = stn_df[stn_df['Variable'] == var].drop(columns=['Variable'], errors='ignore')
                    color = "#d9534f" if "Max" in var else "#5bc0de"
if not var_df.empty:
    html += f"<h5 style='color:{color}; margin-bottom:5px; margin-top:10px; font-size:16px;'>{var} (1991-2020)</h5>" + var_df.to_html(index=False, classes="data-table", na_rep="", border=0).replace('border="0"', '') + "<br>"
            elif is_freq and 'Period' in stn_df.columns:
                for period in stn_df['Period'].unique():
                    per_df = stn_df[stn_df['Period'] == period].drop(columns=['Period'], errors='ignore')
                    if not per_df.empty: html += f"<h5 style='color:#333; margin-bottom:5px; margin-top:10px; font-size:16px;'>{period}</h5>" + per_df.to_html(index=False, classes="data-table", na_rep="", border=0).replace('border="0"', '') + "<br>"
            else:
                html += stn_df.to_html(index=False, classes="data-table", na_rep="", border=0).replace('border="0"', '')
            html += '</div>'
        return html

    if ('climatology_df' in globals() and isinstance(globals()['climatology_df'], pd.DataFrame)
            and not globals()['climatology_df'].empty and 'Variable' in globals()['climatology_df'].columns):
        globals()['climatology_max_df'] = globals()['climatology_df'][globals()['climatology_df']['Variable'] == 'Max Temp'].copy()
        globals()['climatology_min_df'] = globals()['climatology_df'][globals()['climatology_df']['Variable'] == 'Min Temp'].copy()
    else:
        globals()['climatology_max_df'], globals()['climatology_min_df'] = pd.DataFrame(), pd.DataFrame()

    html_clim_thresh = generate_nested_tabs('combined_stats_df', 'subtab-asos')
    html_non_asos = generate_nested_tabs('combined_non_asos_df', 'subtab-supp')
    html_freq = generate_nested_tabs('frequencies_df', 'subtab-freq', is_freq=True)
    html_climatology_max = generate_nested_tabs('climatology_max_df', 'subtab-clim-max', is_clim=True)
    html_climatology_min = generate_nested_tabs('climatology_min_df', 'subtab-clim-min', is_clim=True)
    html_hi_ext = generate_nested_tabs('hi_extremes_df', 'subtab-hi')
    html_wc_ext = generate_nested_tabs('wc_extremes_df', 'subtab-wc')

    # ---------------------------------------------------------
    # PART 4: CONSTRUCT THE UNIFIED HTML PAGE & JAVASCRIPT
    # ---------------------------------------------------------
    js_code = """
<script>
function openStationTab(evt, tabId) {
    var contents = document.getElementsByClassName("station-tab-content");
    for (var i = 0; i < contents.length; i++) contents[i].style.display = "none";
    var links = document.getElementsByClassName("station-tab-link");
    for (var j = 0; j < links.length; j++) links[j].classList.remove("active");
    document.getElementById(tabId).style.display = "block";
    evt.currentTarget.classList.add("active");
}

function applyDateSearch() {
    var s = document.getElementById('search-start-date').value;
    var e = document.getElementById('search-end-date').value;
    var plotIds = ['my_plotly_chart', 'regional_temperature_chart'];
    if (s && e) {
        if (typeof Plotly !== 'undefined') {
            plotIds.forEach(function(id) {
                var plotContainer = document.getElementById(id);
                if (plotContainer) Plotly.relayout(plotContainer, {'xaxis.range': [s + " 00:00:00", e + " 23:59:59"]});
            });
        }
    } else {
        alert("Please select both a start and end date to search for an event.");
    }
}

function resetDateSearch() {
    document.getElementById('search-start-date').value = "";
    document.getElementById('search-end-date').value = "";
    var plotIds = ['my_plotly_chart', 'regional_temperature_chart'];
    if (typeof Plotly !== 'undefined') {
        plotIds.forEach(function(id) {
            var plotContainer = document.getElementById(id);
            if (plotContainer) Plotly.relayout(plotContainer, {'xaxis.autorange': true});
        });
    }
}

function createIEMLink(dateStr) {
    if (!dateStr || dateStr.length < 10) return dateStr;
    var parts = dateStr.split('-');
    if (parts.length === 3) {
        var url = "https://mesonet.agron.iastate.edu/wx/afos/list.phtml?source=KMLB&year=" + parts[0] + "&month=" + parts[1] + "&day=" + parts[2];
        return "<a href='" + url + "' target='_blank' style='color:inherit; text-decoration:underline;' title='View IEM Alerts for " + dateStr + "'>" + dateStr + "</a>";
    }
    return dateStr;
}

function formatDateRanges(dateArr, dualDates, urlMap) {
    if(!dateArr || dateArr.length === 0) return "";
    dateArr = dateArr.filter(function(d) { return d && String(d).length >= 10 && d !== "undefined" && d !== "null"; });
    if(dateArr.length === 0) return "";
    dateArr.sort();
    var ranges = [];
    var start = dateArr[0];
    var prev = dateArr[0];
    var currentDual = (dualDates && Array.isArray(dualDates)) ? dualDates.includes(start) : false;

    for(var i = 1; i <= dateArr.length; i++) {
        var curr = dateArr[i];
        var isDual = (curr && dualDates && Array.isArray(dualDates)) ? dualDates.includes(curr) : false;
        if (curr) {
            var pD = new Date(prev + 'T12:00:00Z');
            if (!isNaN(pD.getTime())) {
                var nD = new Date(pD.getTime() + 86400000);
                var expectedNext = nD.toISOString().split('T')[0];
                if(curr === expectedNext && isDual === currentDual) { prev = curr; continue; }
            }
        }
        var label = currentDual ? " <span style='color:#777; font-size:10px;'><i>(Split/Upgraded)</i></span>" : "";
        var startLink = urlMap && urlMap[start] ? "<a href='" + urlMap[start] + "' target='_blank' style='color:inherit; text-decoration:underline;' title='View Exact WWA'>" + start + "</a>" : createIEMLink(start);
        var prevLink = urlMap && urlMap[prev] ? "<a href='" + urlMap[prev] + "' target='_blank' style='color:inherit; text-decoration:underline;' title='View Exact WWA'>" + prev + "</a>" : createIEMLink(prev);

        if(start === prev) ranges.push(startLink + label);
        else ranges.push(startLink + " to " + prevLink + label);
        start = curr;
        prev = curr;
        currentDual = isDual;
    }
    return ranges.join('<br>');
}

function enlargeHeatRiskLegendBoxes() {
    var chartEl = document.getElementById('my_plotly_chart');
    if (!chartEl) return;
    var legendBars = chartEl.querySelectorAll('path.legendbar');
    legendBars.forEach(function(bar) {
        bar.setAttribute('d', 'M10,10H-10V-10H10Z');
        bar.style.stroke = 'rgba(0, 0, 0, 0.35)';
        bar.style.strokeWidth = '1px';
    });
}

function makeTablesSortable() {
    var tables = document.querySelectorAll('table.sortable-table');
    tables.forEach(function(table) {
        var headers = table.querySelectorAll('th');
        headers.forEach(function(th, index) {
            th.classList.add('sortable-th');
            th.title = "Click to sort";
            th.addEventListener('click', function() { sortHtmlTable(table, index); });
        });
    });
}

function sortHtmlTable(table, colIndex) {
    var rows, switching, i, x, y, shouldSwitch, dir, switchcount = 0;
    switching = true; dir = "asc";
    while (switching) {
        switching = false; rows = table.rows;
        for (i = 1; i < (rows.length - 1); i++) {
            shouldSwitch = false;
            x = rows[i].getElementsByTagName("TD")[colIndex];
            y = rows[i + 1].getElementsByTagName("TD")[colIndex];
            if (!x || !y) continue;
            var xContent = (x.innerText || x.textContent).trim();
            var yContent = (y.innerText || y.textContent).trim();

            var xNum = parseFloat(xContent.replace(/[^0-9.-]/g, ''));
            var yNum = parseFloat(yContent.replace(/[^0-9.-]/g, ''));
            var isNum = !isNaN(xNum) && !isNaN(yNum) && xContent !== '—' && yContent !== '—';

            if (dir == "asc") { if (isNum ? (xNum > yNum) : (xContent.toLowerCase() > yContent.toLowerCase())) { shouldSwitch = true; break; } }
            else if (dir == "desc") { if (isNum ? (xNum < yNum) : (xContent.toLowerCase() < yContent.toLowerCase())) { shouldSwitch = true; break; } }
        }
        if (shouldSwitch) {
            rows[i].parentNode.insertBefore(rows[i + 1], rows[i]);
            switching = true; switchcount++;
        } else {
            if (switchcount == 0 && dir == "asc") { dir = "desc"; switching = true; }
        }
    }
}

function initSummaryBox() {
    var plotEl = document.getElementById('my_plotly_chart');
    var plotContainer = null;

    if (plotEl && plotEl.children.length > 0 && plotEl.children[0].data) { plotContainer = plotEl.children[0]; }
    else if (plotEl && plotEl.data) { plotContainer = plotEl; }

    if (!plotContainer || !plotContainer.data || plotContainer.data.length === 0) {
        setTimeout(initSummaryBox, 500); return;
    }

    try { var wfo_alerts = JSON.parse('REPLACE_WFO_ALERTS'); } catch(e) { var wfo_alerts = []; }
    try { var local_alerts_db = JSON.parse('REPLACE_LOCAL_ALERTS'); } catch(e) { var local_alerts_db = {}; }
    try { var wfo_url_dict = JSON.parse('REPLACE_WFO_URLS'); } catch(e) { var wfo_url_dict = {}; }
    try { var local_url_dict = JSON.parse('REPLACE_LOCAL_URLS'); } catch(e) { var local_url_dict = {}; }

    function updateSummary() {
        try {
            var TRACES_PER_STN = 22;
            if (!plotContainer.data || plotContainer.data.length < TRACES_PER_STN) return;

            var visible_idx = 0;
            for(var i=0; i<plotContainer.data.length; i+=TRACES_PER_STN) {
                if(plotContainer.data[i + 10] && (plotContainer.data[i + 10].visible === true || plotContainer.data[i + 10].visible === undefined)) { visible_idx = i; break; }
            }
            if(!plotContainer.data[visible_idx + 10]) return;

            var current_station = "Unknown";
            if (plotContainer.data[visible_idx + 10] && plotContainer.data[visible_idx + 10].name) {
                current_station = plotContainer.data[visible_idx + 10].name.replace(" Min Temp", "").trim();
            }

            var x_range = (plotContainer.layout && plotContainer.layout.xaxis) ? plotContainer.layout.xaxis.range : null;
            var min_date_str = x_range ? String(x_range[0]).substring(0, 10) : null;
            var max_date_str = x_range ? String(x_range[1]).substring(0, 10) : null;

            var dates = plotContainer.data[visible_idx + 10].x || [];
            var min_temps = plotContainer.data[visible_idx + 10].y || [];
            var max_temps = plotContainer.data[visible_idx + 11].y || [];
            var max_his = plotContainer.data[visible_idx + 12].y || [];
            var max_wbgts = plotContainer.data[visible_idx + 13].y || [];
            var hgts = plotContainer.data[visible_idx + 14].y || [];
            var winds = plotContainer.data[visible_idx + 15].y || [];

            var hr_data = new Array(dates.length).fill(NaN);
            for(var tr=16; tr<=20; tr++) {
                var tr_y = plotContainer.data[visible_idx + tr].y || [];
                for(var j=0; j<tr_y.length; j++) {
                    if (tr_y[j] !== null && tr_y[j] !== undefined && !isNaN(tr_y[j])) { hr_data[j] = tr_y[j]; }
                }
            }

            var max_his_times = plotContainer.data[visible_idx + 12].customdata || [];
            var dew_points = plotContainer.data[visible_idx + 10].customdata || [];

            var hr_counts = {0:0, 1:0, 2:0, 3:0, 4:0};
            var hi_103 = 0, hi_105 = 0, hi_108 = 0, hi_113 = 0, epi_days = 0;
            var c_w5 = 0, c_w10 = 0, c_w15 = 0, c_w20 = 0;
            var wc_40 = 0, wc_30 = 0, wc_20 = 0, wc_10 = 0;

            function makeBucket() { return { dates: [], products: new Set(), urls: {} }; }
            function addToBucket(b, d_str, prod_id, url) {
                if (!b.dates.includes(d_str)) b.dates.push(d_str);
                if (prod_id) b.products.add(prod_id);
                if (url) b.urls[d_str] = url;
            }
            function fmtCount(b) {
                var p = b.products.size;
                var d = b.dates.length;
                return p + " issued <span style='font-size:10.5px;font-weight:normal;color:#64748b;'>(" + d + "d)</span>";
            }

            function classifyAlert(str_val, buckets, d_str, prod_id, url) {
                if (str_val.includes('heat advisory')) {
                    addToBucket(buckets.heat_adv, d_str, prod_id, url);
                } else if (str_val.includes('heat') && str_val.includes('watch')) {
                    addToBucket(buckets.heat_watch, d_str, prod_id, url);
                } else if (str_val.includes('heat') && str_val.includes('warning')) {
                    addToBucket(buckets.heat_warn, d_str, prod_id, url);
                } else if (str_val.includes('frost')) {
                    if (str_val.includes('advisory')) addToBucket(buckets.frost_adv, d_str, prod_id, url);
                } else if (str_val.includes('freeze')) {
                    if (str_val.includes('warning')) addToBucket(buckets.freeze_warn, d_str, prod_id, url);
                    else if (str_val.includes('watch')) addToBucket(buckets.freeze_watch, d_str, prod_id, url);
                } else if (str_val.includes('extreme cold') || str_val.includes('wind chill') || str_val.includes('cold weather')) {
                    if (str_val.includes('warning')) addToBucket(buckets.ext_cold_warn, d_str, prod_id, url);
                    else if (str_val.includes('watch')) addToBucket(buckets.ext_cold_watch, d_str, prod_id, url);
                    else if (str_val.includes('advisory')) addToBucket(buckets.cold_adv, d_str, prod_id, url);
                }
            }

            var wfo_b = {
                heat_warn: makeBucket(), heat_watch: makeBucket(), heat_adv: makeBucket(),
                ext_cold_warn: makeBucket(), ext_cold_watch: makeBucket(), cold_adv: makeBucket(),
                freeze_warn: makeBucket(), freeze_watch: makeBucket(), frost_adv: makeBucket()
            };

            for(var a=0; a<wfo_alerts.length; a++) {
                var a_str = wfo_alerts[a].Date_Str;
                if (!a_str) continue;
                if (min_date_str && max_date_str) { if (a_str < min_date_str || a_str > max_date_str) continue; }

                var alert_val = wfo_alerts[a].Actual_Alert;
                var prod_id = wfo_alerts[a].Product_ID || (a_str + "_" + alert_val);
                if (alert_val && typeof alert_val === 'string') {
                    var str_val = alert_val.toLowerCase();
                    var direct_url = wfo_url_dict[a_str + "_" + str_val];
                    classifyAlert(str_val, wfo_b, a_str, prod_id, direct_url);
                }
            }

            var stn_b = {
                heat_warn: makeBucket(), heat_watch: makeBucket(), heat_adv: makeBucket(),
                ext_cold_warn: makeBucket(), ext_cold_watch: makeBucket(), cold_adv: makeBucket(),
                freeze_warn: makeBucket(), freeze_watch: makeBucket(), frost_adv: makeBucket()
            };

            var stn_local_list = local_alerts_db[current_station] || [];
            for (var k = 0; k < stn_local_list.length; k++) {
                var rec = stn_local_list[k];
                var d_str = rec.Date_Str;
                if (!d_str) continue;
                if (min_date_str && max_date_str) { if (d_str < min_date_str || d_str > max_date_str) continue; }

                var alert_val = rec.Actual_Alert;
                var prod_id = rec.Product_ID || (d_str + "_" + alert_val);
                if (alert_val && typeof alert_val === 'string') {
                    var str_val = alert_val.toLowerCase();
                    var direct_url = local_url_dict[current_station + "_" + d_str + "_" + str_val];
                    classifyAlert(str_val, stn_b, d_str, prod_id, direct_url);
                }
            }

            var top_t = -999, top_hi = -999, top_wbgt = -999, top_dp = -999, top_wnd = -999, top_500 = -999, top_hr = -999;
            var low_t = 999, low_wc = 999;
            var top_t_d = '', top_hi_d = '', top_hi_t = '', top_wbgt_d = '', top_dp_d = '', top_wnd_d = '', top_500_d = '', top_hr_d = '', low_t_d = '', low_wc_d = '';

            for(var j=0; j<dates.length; j++) {
                var raw_d = dates[j];
                if(!raw_d) continue;
                var d_str = (raw_d instanceof Date) ? raw_d.toISOString().substring(0, 10) : String(raw_d).substring(0, 10);
                if (min_date_str && max_date_str) { if (d_str < min_date_str || d_str > max_date_str) continue; }

                if (max_his[j] !== null && max_his[j] !== undefined && !isNaN(max_his[j])) {
                    var hi = parseFloat(max_his[j]);
                    var hi_t_raw = max_his_times[j];
                    var hi_time = hi_t_raw ? (Array.isArray(hi_t_raw) ? hi_t_raw[0] : hi_t_raw) : '';
                    if(hi >= 103) hi_103++; if(hi >= 105) hi_105++; if(hi >= 108) hi_108++; if(hi >= 113) hi_113++;
                    if(!isNaN(hi) && hi > top_hi) { top_hi = hi; top_hi_d = d_str; top_hi_t = hi_time; }
                }

                var hr = parseInt(hr_data[j]);
                if(!isNaN(hr) && hr >= 0 && hr <= 4) {
                    hr_counts[hr]++;
                    if(hr > top_hr) { top_hr = hr; top_hr_d = d_str; }
                }

                var mint = parseFloat(min_temps[j]), maxt = parseFloat(max_temps[j]);
                if(mint >= 75 && maxt >= 95) epi_days++;
                if(!isNaN(maxt) && maxt > top_t) { top_t = maxt; top_t_d = d_str; }
                if(!isNaN(mint) && mint < low_t) { low_t = mint; low_t_d = d_str; }

                var wbgt = parseFloat(max_wbgts[j]);
                if(!isNaN(wbgt) && wbgt > top_wbgt) { top_wbgt = wbgt; top_wbgt_d = d_str; }

                var dp_raw = dew_points[j];
                var dp = parseFloat(Array.isArray(dp_raw) ? dp_raw[0] : dp_raw);
                if(!isNaN(dp) && dp > top_dp) { top_dp = dp; top_dp_d = d_str; }

                var hgt = parseFloat(hgts[j]);
                if(!isNaN(hgt) && hgt > top_500) { top_500 = hgt; top_500_d = d_str; }

                var w_spd = parseFloat(winds[j]);
                if(!isNaN(w_spd)) {
                    if(w_spd > top_wnd) { top_wnd = w_spd; top_wnd_d = d_str; }
                    if(w_spd >= 5)  c_w5++;
                    if(w_spd >= 10) c_w10++;
                    if(w_spd >= 15) c_w15++;
                    if(w_spd >= 20) c_w20++;
                }

                var wc = mint;
                if (!isNaN(mint) && !isNaN(w_spd) && mint <= 50 && w_spd > 3.0) {
                    var v_mph = w_spd * 1.15078;
                    wc = 35.74 + (0.6215 * mint) - (35.75 * Math.pow(v_mph, 0.16)) + (0.4275 * mint * Math.pow(v_mph, 0.16));
                }
                if (!isNaN(wc)) {
                    if (wc < low_wc) { low_wc = wc; low_wc_d = d_str; }
                    if (wc <= 40) wc_40++;
                    if (wc <= 30) wc_30++;
                    if (wc <= 20) wc_20++;
                    if (wc <= 10) wc_10++;
                }
            }

            function buildAlertCard(title, b) {
                var dual_heat = b.heat_adv.dates.filter(function(v) { return b.heat_warn.dates.includes(v); });
                var dual_cold = b.cold_adv.dates.filter(function(v) { return b.ext_cold_warn.dates.includes(v); });
                var dual_freeze = b.frost_adv.dates.filter(function(v) { return b.freeze_warn.dates.includes(v); });

                return "<div class='summary-section' style='min-width:290px; max-width:340px;'><div class='summary-title'>" + title + "</div>" +
                    "<div style='border-bottom:1px solid #e2e8f0; font-weight:bold; margin-bottom:4px; padding-bottom:2px; font-size:11px; color:#475569;'>HEAT ALERTS</div>" +
                    "<div class='stat-row'><span>Extreme Heat Warnings</span><b>" + fmtCount(b.heat_warn) + "</b></div>" +
                    "<div class='stat-row'><span>Extreme Heat Watches</span><b>" + fmtCount(b.heat_watch) + "</b></div>" +
                    "<div class='stat-row'><span>Heat Advisories</span><b>" + fmtCount(b.heat_adv) + "</b></div>" +
                    "<div style='border-bottom:1px solid #e2e8f0; font-weight:bold; margin-top:8px; margin-bottom:4px; padding-bottom:2px; font-size:11px; color:#475569;'>COLD WEATHER ALERTS</div>" +
                    "<div class='stat-row'><span>Extreme Cold Warnings</span><b>" + fmtCount(b.ext_cold_warn) + "</b></div>" +
                    "<div class='stat-row'><span>Extreme Cold Watches</span><b>" + fmtCount(b.ext_cold_watch) + "</b></div>" +
                    "<div class='stat-row'><span>Cold Weather Advisories</span><b>" + fmtCount(b.cold_adv) + "</b></div>" +
                    "<div style='border-bottom:1px solid #e2e8f0; font-weight:bold; margin-top:8px; margin-bottom:4px; padding-bottom:2px; font-size:11px; color:#475569;'>FROST / FREEZE ALERTS</div>" +
                    "<div class='stat-row'><span>Freeze Warnings</span><b>" + fmtCount(b.freeze_warn) + "</b></div>" +
                    "<div class='stat-row'><span>Freeze Watches</span><b>" + fmtCount(b.freeze_watch) + "</b></div>" +
                    "<div class='stat-row'><span>Frost Advisories</span><b>" + fmtCount(b.frost_adv) + "</b></div>" +
                    "<div style='margin-top:8px; font-size:11.5px; max-height:165px; overflow-y:auto; border:1px solid #e2e8f0; padding:6px; background:#fff; border-radius:4px; font-weight:normal; text-align:left; line-height:1.4;'>" +
                    "<div style='border-bottom:1px solid #e2e8f0; font-weight:bold; margin-bottom:4px; padding-bottom:2px; font-size:11px; color:#475569;'>HEAT ALERTS</div>" +
                    "<strong style='color:#FF0000'>Extreme Heat Warnings:</strong><br>" + (formatDateRanges(b.heat_warn.dates, dual_heat, b.heat_warn.urls) || "None") + "<br><br>" +
                    "<strong style='color:#B22222'>Extreme Heat Watches:</strong><br>" + (formatDateRanges(b.heat_watch.dates, [], b.heat_watch.urls) || "None") + "<br><br>" +
                    "<strong style='color:#FF8C00'>Heat Advisories:</strong><br>" + (formatDateRanges(b.heat_adv.dates, dual_heat, b.heat_adv.urls) || "None") + "<br><br>" +
                    "<div style='border-bottom:1px solid #e2e8f0; font-weight:bold; margin-bottom:4px; padding-bottom:2px; font-size:11px; color:#475569;'>COLD WEATHER ALERTS</div>" +
                    "<strong style='color:#000080'>Extreme Cold Warnings (prev. Wind Chill):</strong><br>" + (formatDateRanges(b.ext_cold_warn.dates, dual_cold, b.ext_cold_warn.urls) || "None") + "<br><br>" +
                    "<strong style='color:#4682B4'>Extreme Cold Watches (prev. Wind Chill):</strong><br>" + (formatDateRanges(b.ext_cold_watch.dates, [], b.ext_cold_watch.urls) || "None") + "<br><br>" +
                    "<strong style='color:#00BFFF'>Cold Weather Advisories (prev. Wind Chill):</strong><br>" + (formatDateRanges(b.cold_adv.dates, dual_cold, b.cold_adv.urls) || "None") + "<br><br>" +
                    "<div style='border-bottom:1px solid #e2e8f0; font-weight:bold; margin-bottom:4px; padding-bottom:2px; font-size:11px; color:#475569;'>FROST / FREEZE ALERTS</div>" +
                    "<strong style='color:#4B0082'>Freeze Warnings:</strong><br>" + (formatDateRanges(b.freeze_warn.dates, dual_freeze, b.freeze_warn.urls) || "None") + "<br><br>" +
                    "<strong style='color:#008B8B'>Freeze Watches:</strong><br>" + (formatDateRanges(b.freeze_watch.dates, [], b.freeze_watch.urls) || "None") + "<br><br>" +
                    "<strong style='color:#6495ED'>Frost Advisories:</strong><br>" + (formatDateRanges(b.frost_adv.dates, dual_freeze, b.frost_adv.urls) || "None") + "</div></div>";
            }

            top_t = top_t === -999 ? "N/A" : top_t.toFixed(1) + "°F<br><span style='font-size:10px;font-weight:normal;color:#666;'>" + top_t_d + "</span>";
            low_t = low_t === 999 ? "N/A" : low_t.toFixed(1) + "°F<br><span style='font-size:10px;font-weight:normal;color:#666;'>" + low_t_d + "</span>";
            low_wc = low_wc === 999 ? "N/A" : low_wc.toFixed(1) + "°F<br><span style='font-size:10px;font-weight:normal;color:#666;'>" + low_wc_d + "</span>";
            top_hi = top_hi === -999 ? "N/A" : top_hi.toFixed(1) + "°F<br><span style='font-size:10px;font-weight:normal;color:#666;'>" + top_hi_d + (top_hi_t ? " at " + top_hi_t : "") + "</span>";
            top_wbgt = top_wbgt === -999 ? "N/A" : top_wbgt.toFixed(1) + "°F<br><span style='font-size:10px;font-weight:normal;color:#666;'>" + top_wbgt_d + "</span>";
            top_dp = top_dp === -999 ? "N/A" : top_dp.toFixed(1) + "°F<br><span style='font-size:10px;font-weight:normal;color:#666;'>" + top_dp_d + "</span>";
            top_wnd = top_wnd === -999 ? "N/A" : top_wnd.toFixed(1) + " kts<br><span style='font-size:10px;font-weight:normal;color:#666;'>" + top_wnd_d + "</span>";
            top_500 = top_500 === -999 ? "N/A" : top_500.toFixed(0) + " m<br><span style='font-size:10px;font-weight:normal;color:#666;'>" + top_500_d + "</span>";
            top_hr = top_hr === -999 ? "N/A" : "Level " + top_hr + "<br><span style='font-size:10px;font-weight:normal;color:#666;'>" + top_hr_d + "</span>";

            var html = "<div class='summary-section'><div class='summary-title'>HeatRisk Categories</div>" +
                "<div class='stat-row'><span><span class='hr-legend-box' style='background:#008000;'></span> 0 (Little/None)</span><b>" + hr_counts[0] + "</b></div>" +
                "<div class='stat-row'><span><span class='hr-legend-box' style='background:#FFD700;'></span> 1 (Minor)</span><b>" + hr_counts[1] + "</b></div>" +
                "<div class='stat-row'><span><span class='hr-legend-box' style='background:#FF8C00;'></span> 2 (Moderate)</span><b>" + hr_counts[2] + "</b></div>" +
                "<div class='stat-row'><span><span class='hr-legend-box' style='background:#FF0000;'></span> 3 (Major)</span><b>" + hr_counts[3] + "</b></div>" +
                "<div class='stat-row'><span><span class='hr-legend-box' style='background:#8B008B;'></span> 4 (Extreme)</span><b>" + hr_counts[4] + "</b></div></div>";

            html += "<div class='summary-section' style='min-width:210px;'><div class='summary-title'>Period Maximums & Minimums</div><div class='stat-row'><span>Highest Temp</span><b>" + top_t + "</b></div><div class='stat-row'><span>Lowest Temp</span><b>" + low_t + "</b></div><div class='stat-row'><span>Lowest Wind Chill</span><b>" + low_wc + "</b></div><div class='stat-row'><span>Highest Heat Index</span><b>" + top_hi + "</b></div><div class='stat-row'><span>Highest WBGT</span><b>" + top_wbgt + "</b></div><div class='stat-row'><span>Highest Dew Point</span><b>" + top_dp + "</b></div><div class='stat-row'><span>Max Wind Speed</span><b>" + top_wnd + "</b></div><div class='stat-row'><span>Highest HeatRisk</span><b>" + top_hr + "</b></div></div>";

            html += "<div class='summary-section'><div class='summary-title'>Apparent Temperature Thresholds</div>" +
                "<div class='stat-row'><span>Heat Index ≥ 103°F</span><b>" + hi_103 + " days</b></div>" +
                "<div class='stat-row'><span>Heat Index ≥ 105°F</span><b>" + hi_105 + " days</b></div>" +
                "<div class='stat-row'><span>Heat Index ≥ 108°F</span><b>" + hi_108 + " days</b></div>" +
                "<div class='stat-row'><span>Heat Index ≥ 113°F</span><b>" + hi_113 + " days</b></div>" +
                "<div style='width:100%; height:1px; background:#cbd5e1; margin:6px 0;'></div>" +
                "<div class='stat-row'><span>Wind Chill ≤ 40°F</span><b>" + wc_40 + " days</b></div>" +
                "<div class='stat-row'><span>Wind Chill ≤ 30°F</span><b>" + wc_30 + " days</b></div>" +
                "<div class='stat-row'><span>Wind Chill ≤ 20°F</span><b>" + wc_20 + " days</b></div>" +
                "<div class='stat-row'><span>Wind Chill ≤ 10°F</span><b>" + wc_10 + " days</b></div></div>";

            html += buildAlertCard("Total WFO MLB Alerts", wfo_b);
            html += buildAlertCard("Local ASOS/AWOS Zone Alerts", stn_b);

            html += "<div class='summary-section'><div class='summary-title'>Peak Wind Thresholds</div><div class='stat-row'><span>≥ 5 kts</span><b>" + c_w5 + " days</b></div><div class='stat-row'><span>≥ 10 kts</span><b>" + c_w10 + " days</b></div><div class='stat-row'><span>≥ 15 kts</span><b>" + c_w15 + " days</b></div><div class='stat-row'><span>≥ 20 kts</span><b>" + c_w20 + " days</b></div></div>";

            document.getElementById('summary-box').innerHTML = html;
        } catch(e) {
            document.getElementById('summary-box').innerHTML = "<div style='color:red; font-size:14px; text-align:left; width:100%;'><b>❌ Script UI Error Detected:</b><br>" + e.message + "</div>";
            console.error("Summary execution failed: ", e);
        }
    }

    plotContainer.on('plotly_relayout', function() { setTimeout(function() { updateSummary(); enlargeHeatRiskLegendBoxes(); }, 50); });
    plotContainer.on('plotly_restyle', function() { setTimeout(function() { updateSummary(); enlargeHeatRiskLegendBoxes(); }, 50); });
    plotContainer.on('plotly_update', function() { setTimeout(function() { updateSummary(); enlargeHeatRiskLegendBoxes(); }, 50); });
    plotContainer.on('plotly_afterplot', enlargeHeatRiskLegendBoxes);

    updateSummary(); enlargeHeatRiskLegendBoxes();
    setInterval(enlargeHeatRiskLegendBoxes, 400);
}

function openDataTab(evt, tabId) {
    var tabContents = document.getElementsByClassName("tab-content");
    for (var i = 0; i < tabContents.length; i++) { tabContents[i].style.display = "none"; }
    var tabLinks = document.getElementsByClassName("tab-link");
    for (var i = 0; i < tabLinks.length; i++) { tabLinks[i].className = tabLinks[i].className.replace(" active", ""); }
    document.getElementById(tabId).style.display = "block";
    evt.currentTarget.className += " active";
}

function openSubTab(evt, groupClass, tabId) {
    var contents = document.getElementsByClassName(groupClass + "-content");
    for (var i = 0; i < contents.length; i++) { contents[i].style.display = "none"; }
    var links = document.getElementsByClassName(groupClass + "-link");
    for (var i = 0; i < links.length; i++) { links[i].className = links[i].className.replace(" active", ""); }
    document.getElementById(tabId).style.display = "block";
    evt.currentTarget.className += " active";
}

window.addEventListener('load', function() {
    initSummaryBox(); setTimeout(makeTablesSortable, 1000);
});
</script>
"""
    js_code = js_code.replace('REPLACE_WFO_ALERTS', wfo_alerts_js_str).replace('REPLACE_LOCAL_ALERTS', local_alerts_js_str).replace('REPLACE_WFO_URLS', json.dumps(wfo_alert_urls)).replace('REPLACE_LOCAL_URLS', json.dumps(local_alert_urls))

    page_styles = """
    <style>
    body { margin: 0; padding: 0; font-family: 'Segoe UI', Tahoma, sans-serif; background-color: #f4f6f9; color: #333; overflow-x: hidden; display: block !important; height: auto !important; min-height: 100vh; justify-content: initial !important; align-items: initial !important; }
    .page-wrapper { display: flex; flex-direction: column; align-items: center; width: 100%; padding-bottom: 40px; padding-top: 20px;}
    .dashboard-container { width: 100%; max-width: 1700px; padding: 0 20px; box-sizing: border-box; }
    .date-search-bar { display: flex; align-items: center; justify-content: center; background: #ffffff; padding: 15px 25px; border-radius: 8px; box-shadow: 0 2px 8px rgba(0,0,0,0.05); margin-bottom: -20px; margin-top: 5px; gap: 15px; border: 1px solid #e2e8f0; border-top: 3px solid #1e3a8a; position: relative; z-index: 15; }
    .date-search-bar label { font-weight: bold; color: #1e3a8a; font-size: 15px; }
    .date-search-bar input[type="date"] { padding: 8px 12px; border: 1px solid #cbd5e1; border-radius: 4px; font-family: inherit; color: #333; outline: none; cursor: pointer; }
    .date-search-bar input[type="date"]:focus { border-color: #3b82f6; box-shadow: 0 0 0 2px rgba(59, 130, 246, 0.2); }
    .date-search-bar button { padding: 8px 16px; border: none; border-radius: 4px; font-weight: bold; cursor: pointer; transition: background 0.2s; font-size: 13px; }
    .btn-apply { background: #1e3a8a; color: white; }
    .btn-apply:hover { background: #172554; }
    .btn-reset { background: #e2e8f0; color: #334155; }
    .btn-reset:hover { background: #cbd5e1; }
    .chart-wrapper { width: 100%; min-height: 850px; position: relative; margin-top: 40px; padding: 20px; box-sizing: border-box; background: white; border-radius: 8px; box-shadow: 0 2px 8px rgba(0,0,0,0.05); overflow: visible !important; z-index: 10; }
    #my_plotly_chart { width: 100%; height: 850px; }
    .cartesianlayer .xy2 .scatterlayer, .cartesianlayer [class*="xy2"] .scatterlayer, .cartesianlayer .xy2 .scatterlayer .point, .cartesianlayer .xy2 .scatterlayer .points { display: none !important; opacity: 0 !important; visibility: hidden !important; }
    .summary-footer { background-color: #ffffff; border: 1px solid #dee2e6; border-top: 3px solid #1e3a8a; padding: 20px; margin-top: 40px; border-radius: 8px; box-shadow: 0 2px 8px rgba(0,0,0,0.05); }
    #summary-box { display: flex; flex-direction: row; gap: 15px; justify-content: center; flex-wrap: wrap; }
    .summary-section { flex: 1; min-width: 180px; max-width: 250px; background: #f8fafc; padding: 12px; border-radius: 6px; border: 1px solid #e2e8f0; font-size: 13px; }
    .summary-title { font-weight: bold; border-bottom: 2px solid #e2e8f0; padding-bottom: 5px; margin-bottom: 8px; color: #1e3a8a; }
    .stat-row { display: flex; justify-content: space-between; margin-bottom: 4px; border-bottom: 1px dashed #e2e8f0; padding-bottom: 2px; align-items:center; }
    .stat-row b { text-align: right; line-height: 1.2; }
    .hr-legend-box { display: inline-block; width: 16px; height: 16px; border-radius: 3px; vertical-align: middle; margin-right: 6px; border: 1px solid rgba(0, 0, 0, 0.25); }
    .feature-section { width: 100%; max-width: 1700px; background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 22px; margin-top: 24px; box-sizing: border-box; box-shadow: 0 2px 8px rgba(0,0,0,0.05); overflow-x: auto; }
    .feature-note { color: #64748b; background: #f8fafc; border-left: 4px solid #94a3b8; padding: 12px 15px; }
    .feature-subheading { color: #1e3a8a; font-size: 18px; font-weight: 700; margin: 18px 0 10px; padding: 0 0 8px; border-bottom: 1px solid #cbd5e1; }
    .feature-chart { width: 100%; overflow-x: auto; }
    .section-divider { width: 100%; height: 2px; background: #e5e7eb; margin: 50px 0 30px 0; position: relative; z-index: 1; }
    .matrix-section { width: 100%; max-width: 2650px; background: white; border-radius: 8px; padding: 25px; box-sizing: border-box; box-shadow: 0 2px 8px rgba(0,0,0,0.05); margin-top: 20px; overflow-x: auto; z-index: 1;}
    .matrix-title { color: #1e3a8a; margin-top: 0; margin-bottom: 10px; font-size: 22px; border-bottom: 2px solid #f1f5f9; padding-bottom: 10px; }
    .p-note { font-size: 14px; color: #555; line-height: 1.5; margin-bottom: 20px; background: #f8fafc; padding: 12px 15px; border-left: 4px solid #3b82f6; border-radius: 0 4px 4px 0; }
    .data-tabs { margin: 20px 0; border-bottom: 2px solid #ccc; display: flex; gap: 5px; justify-content: flex-start; width: 100%; }
    .station-data-tabs { display:flex; flex-wrap:wrap; gap:6px; margin:14px 0 0; }
    .station-tab-link { background:#f1f5f9; border:1px solid #cbd5e1; border-bottom:none; border-radius:5px 5px 0 0; padding:9px 14px; cursor:pointer; font-size:14px; font-weight:700; color:#334155; }
    .station-tab-link:hover { background:#e2e8f0; }
    .station-tab-link.active { background:#1e3a8a; color:#fff; border-color:#1e3a8a; }
    .station-tab-content { display:none; background:#fff; padding:16px; border:1px solid #cbd5e1; overflow-x:auto; margin-bottom:20px; }
    .tab-link { background-color: #f1f1f1; border: 1px solid #ccc; border-bottom: none; border-radius: 5px 5px 0 0; outline: none; cursor: pointer; padding: 10px 16px; font-size: 16px; transition: 0.3s; }
    .tab-link:hover { background-color: #ddd; }
    .tab-link.active { background-color: #1e3a8a; color: white; font-weight: bold; border-color: #1e3a8a; }
    .tab-content { display: none; background: white; padding: 20px; border: 1px solid #ccc; border-radius: 0 5px 5px 5px; overflow-x: auto; box-shadow: 0px 2px 5px rgba(0,0,0,0.1); width: 100%; box-sizing: border-box; margin-bottom: 20px;}
    .sub-tabs { display: flex; gap: 5px; margin-top: 10px; border-bottom: 2px solid #e2e8f0; overflow-x: auto; flex-wrap: wrap; }
    .sub-tab-link { background: #f8fafc; border: 1px solid #e2e8f0; border-bottom: none; padding: 8px 14px; cursor: pointer; border-radius: 4px 4px 0 0; font-size: 14px; font-weight: 600; color: #475569; transition: 0.2s;}
    .sub-tab-link:hover { background: #e2e8f0; }
    .sub-tab-link.active { background: #3b82f6; color: white; border-color: #3b82f6; }
    .sub-tab-content { display: none; padding-top: 15px; }
    .data-table { width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 13.5px; }
    .data-table th, .data-table td { border: 1px solid #e2e8f0; padding: 6px; text-align: center; }
    .data-table th { background-color: #f1f5f9; position: sticky; top: 0; font-weight: bold; color: #1e3a8a; }
    .data-table tr:nth-child(even) { background-color: #f8fafc; }
    .data-table tr:hover { background-color: #e2e8f0; }
    th.sortable-th { cursor: pointer; position: relative; padding-right: 18px; }
    th.sortable-th:hover { background-color: #d1d5db; }
    th.sortable-th::after { content: '↕'; position: absolute; right: 4px; color: #94a3b8; font-size: 11px; top: 50%; transform: translateY(-50%); }
    .updatemenu-button > path { display: none !important; }
    </style>
    """

    unified_html = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8" />
    <title>WFO Melbourne Temperature Dashboard</title>
    {page_styles}
</head>
<body>
    <div class="page-wrapper">
        <div class="dashboard-container">
            <div class="date-search-bar">
                <label>📅 Find Specific Event:</label>
                <input type="date" id="search-start-date" title="Start Date">
                <span style="color:#64748b; font-weight:600;">to</span>
                <input type="date" id="search-end-date" title="End Date">
                <button class="btn-apply" onclick="applyDateSearch()">Search Range</button>
                <button class="btn-reset" onclick="resetDateSearch()">Clear</button>
            </div>
            <div class="chart-wrapper">
                {m_html}
            </div>
            <div class="summary-footer">
                <div id="summary-box"><b>Calculating Statistical Summary...</b></div>
            </div>
        </div>

        <div class="feature-section">
            <h2 class="matrix-title">Annual Heat-Event Comparison by Station</h2>
            <p class="p-note">Annual totals and streak metrics summarize heat exposure, warm nights, dewpoint exposure, temperature departures, and degree days. Interpret incomplete current-year totals as year-to-date.</p>
            {annual_event_html}
        </div>

        <div class="section-divider"></div>

        <div class="matrix-section">
            <h2 class="matrix-title">Statistical Significance Matrix (Sorted by Influence)</h2>
            <p class="p-note">
                <b>Predictor Ranking:</b> Columns are dynamically ordered from left to right based on their average absolute correlation strength across all target metrics and all weather stations.<br>
                <b>Upper Air Sounding Proxy:</b> 500 hPa heights are computed via the closest weather balloon launch site mapped in the configuration.<br>
                <b>Statistical Rigor:</b> Cell labels display both the Pearson correlation (<b>r</b>) and the exact P-Value (<b>p</b>). Relationships with <b>p ≤ 0.05</b> denote statistically robust signals. Use the dropdown below to switch analyzing sites.
            </p>
            {p_html}

            <br><br>
            <h2 class="matrix-title">Historical Climate Data & Thresholds</h2>
            <div class="data-tabs">
                <button class="tab-link active" onclick="openDataTab(event, 'tab-climate')">Historical Climate Thresholds (Heat & Cold)</button>
                <button class="tab-link" onclick="openDataTab(event, 'tab-freq')">Threshold Frequencies</button>
                <button class="tab-link" onclick="openDataTab(event, 'tab-clim-max')">1991-2020 Climatology (Max Temp)</button>
                <button class="tab-link" onclick="openDataTab(event, 'tab-clim-min')">1991-2020 Climatology (Min Temp)</button>
                <button class="tab-link" onclick="openDataTab(event, 'tab-hi-ext')">Max Heat Index Extremes</button>
                <button class="tab-link" onclick="openDataTab(event, 'tab-wc-ext')">Min Wind Chill Extremes</button>
            </div>

            <div id="tab-climate" class="tab-content" style="display: block;">
                <h3 style="color:#1e3a8a; margin-top:0;">Historical Climate Thresholds (ASOS)</h3>
                {html_clim_thresh}
                <br><br>
                <h3 style="color:#1e3a8a; margin-top:0;">Historical Climate Thresholds (Supplemental Sites)</h3>
                {html_non_asos}
            </div>

            <div id="tab-freq" class="tab-content">
                <h3 style="color:#1e3a8a; margin-top:0;">Temperature Threshold Frequencies (Counts & Percentages)</h3>
                {html_freq}
            </div>

            <div id="tab-clim-max" class="tab-content">
                <h3 style="color:#1e3a8a; margin-top:0;">1991-2020 Daily Climatology Percentiles (Max Temp)</h3>
                {html_climatology_max}
            </div>

            <div id="tab-clim-min" class="tab-content">
                <h3 style="color:#1e3a8a; margin-top:0;">1991-2020 Daily Climatology Percentiles (Min Temp)</h3>
                {html_climatology_min}
            </div>

            <div id="tab-hi-ext" class="tab-content">
                <h3 style="color:#1e3a8a; margin-top:0;">Maximum Heat Index Extremes (Since 1952)</h3>
                {html_hi_ext}
            </div>

            <div id="tab-wc-ext" class="tab-content">
                <h3 style="color:#1e3a8a; margin-top:0;">Minimum Wind Chill Extremes (Since 1952)</h3>
                {html_wc_ext}
            </div>
        </div>
    </div>
    {js_code}
</body>
</html>"""

    output_filename = "Heat_Effectiveness_Dashboard.html"
    with open(output_filename, "w", encoding="utf-8") as f:
        f.write(unified_html)

    print(f"\nCompressing payload ({time.time() - t0:.1f}s elapsed)...")
    minified_html = "\n".join([line.strip() for line in unified_html.split("\n") if line.strip() != ""])

    bytes_io = io.BytesIO()
    with gzip.GzipFile(fileobj=bytes_io, mode='wb', compresslevel=6) as f_out:
        f_out.write(minified_html.encode('utf-8'))
    compressed_b64_str = base64.b64encode(bytes_io.getvalue()).decode('utf-8')

    bootstrap_wrapper = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>Loading Temperature Analytics System...</title>
    <style>
        body {{ font-family: sans-serif; display: flex; flex-direction: column; align-items: center; justify-content: center; height: 100vh; background: #f4f6f9; color: #333; margin:0; }}
        .loader {{ border: 5px solid #f3f3f3; border-top: 5px solid #1e3a8a; border-radius: 50%; width: 40px; height: 40px; animation: spin 1s linear infinite; margin-bottom: 15px; }}
        @keyframes spin {{ 0% {{ transform: rotate(0deg); }} 100% {{ transform: rotate(360deg); }} }}
    </style>
    <script src="https://cdnjs.cloudflare.com/ajax/libs/pako/2.1.0/pako.min.js"></script>
</head>
<body>
    <div id="loader-ui" style="display:flex; flex-direction:column; align-items:center;">
        <div class="loader"></div>
        <div id="status">Decompressing multi-decade operational metrics...</div>
    </div>
    <script>
        setTimeout(function() {{
            try {{
                var data = pako.ungzip(new Uint8Array(atob("{compressed_b64_str}").split('').map(function(x){{ return x.charCodeAt(0); }})), {{ to: 'string' }});
                document.open(); document.write(data); document.close();
            }} catch(e) {{
                document.getElementById('status').innerHTML = "❌ Browser decompression error: " + e;
            }}
        }}, 50);
    </script>
</body>
</html>"""

    index_path = BASE_DIR / "index.html"
    index_path.write_text(bootstrap_wrapper, encoding="utf-8")
    print(f"✅ Dashboard generated: {output_filename}")
    print(f"✅ GitHub Pages entry point generated: {index_path}")
    print("GitHub Actions will commit index.html and the refreshed CSV outputs.")

# ==========================================
# CELL 2 (HEADLESS): CHART & DASHBOARD GENERATION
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
# ==========================================
# CELL 2 (HEADLESS): CHART & DASHBOARD GENERATION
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
    if pd.isna(x) or x is None:
        return np.nan
    try:
        v = float(x)
        if v < 0 or v > 4.0:
            return np.nan
        if 0 <= v <= 4:
            return float(round(v))
    except (ValueError, TypeError):
        pass

    s = str(x).strip().lower()
    if s in ['none', '0', '0.0']:
        return 0.0
    if s in ['nan', 'null', 'unknown', 'n/a', 'false', 'true', '']:
        return np.nan
    if any(k in s for k in ['extreme', 'magenta', 'purple']):
        return 4.0
    if any(k in s for k in ['major', 'red']):
        return 3.0
    if any(k in s for k in ['moderate', 'orange']):
        return 2.0
    if any(k in s for k in ['minor', 'yellow']):
        return 1.0
    if any(k in s for k in ['little', 'no risk', 'low']):
        return 0.0

    match = re.search(r'(?:level|cat|risk|category)\s*([0-4])', s)
    if match:
        return float(match.group(1))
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
    if pd.isna(x) or x is None:
        return np.nan
    try:
        v = float(x)
        if v < 0 or v > 4.0:
            return np.nan
        if 0 <= v <= 4:
            return float(round(v))
    except (ValueError, TypeError):
        pass

    s = str(x).strip().lower()
    if s in ['none', '0', '0.0']:
        return 0.0
    if s in ['nan', 'null', 'unknown', 'n/a', 'false', 'true', '']:
        return np.nan
    if any(k in s for k in ['extreme', 'magenta', 'purple']):
        return 4.0
    if any(k in s for k in ['major', 'red']):
        return 3.0
    if any(k in s for k in ['moderate', 'orange']):
        return 2.0
    if any(k in s for k in ['minor', 'yellow']):
        return 1.0
    if any(k in s for k in ['little', 'no risk', 'low']):
        return 0.0

    match = re.search(r'(?:level|cat|risk|category)\s*([0-4])', s)
    if match:
        return float(match.group(1))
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

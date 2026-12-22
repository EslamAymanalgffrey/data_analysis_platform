"""Data-type detection and validation of loaded data."""
import numpy as np
import pandas as pd

from .helpers import is_text_dtype, unique_names


def split_columns(df):
    """Detect numeric, categorical and datetime columns automatically."""
    numeric = df.select_dtypes(include=np.number).columns.tolist()
    datetime_cols = df.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()
    categorical = [c for c in df.columns if c not in numeric and c not in datetime_cols]
    return numeric, categorical, datetime_cols


def is_identifier(series, name=""):
    """Heuristic: does this column look like an ID (should not be scaled/encoded)?"""
    n = series.notna().sum()
    if n < 10:
        return False
    ratio = series.nunique(dropna=True) / n
    name_hint = str(name).lower().replace(" ", "_")
    name_hint = name_hint == "id" or name_hint.endswith("_id") or name_hint.endswith("id")
    is_int_like = pd.api.types.is_integer_dtype(series) or is_text_dtype(series)
    if name_hint and ratio > 0.9:
        return True
    return bool(ratio >= 0.999 and is_int_like)


def low_cardinality_columns(df, cols, limit=30):
    """Columns with a small number of distinct values (good for grouping/colour)."""
    return [c for c in cols if df[c].nunique(dropna=True) <= limit]


def column_summary(df):
    """One row per column: type, kind, missing and unique counts."""
    numeric, _, dts = split_columns(df)
    rows = []
    for c in df.columns:
        kind = "Numerical" if c in numeric else ("Datetime" if c in dts else "Categorical")
        miss = int(df[c].isna().sum())
        rows.append({
            "Column": c,
            "Data Type": str(df[c].dtype),
            "Kind": kind,
            "Non-Null": int(df[c].notna().sum()),
            "Missing": miss,
            "Missing %": round(miss / len(df) * 100, 2) if len(df) else 0.0,
            "Unique": int(df[c].nunique(dropna=True)),
        })
    return pd.DataFrame(rows)


def missing_table(df):
    """Missing count and percentage for each column."""
    t = column_summary(df)[["Column", "Data Type", "Missing", "Missing %"]]
    return t.sort_values("Missing", ascending=False).reset_index(drop=True)


ISO_DATE = r"\d{4}-\d{1,2}-\d{1,2}([ T]\d{1,2}:\d{2}(:\d{2}(\.\d+)?)?)?"


def normalize_frame(df):
    """Make any loaded table safe for analysis: clean names, one type per column."""
    out = df.copy()
    out.columns = unique_names([str(c).strip() or "Unnamed" for c in out.columns])
    for c in out.columns:
        s = out[c]
        if pd.api.types.is_timedelta64_dtype(s):
            out[c] = s.dt.total_seconds()
        elif isinstance(s.dtype, pd.DatetimeTZDtype):
            out[c] = s.dt.tz_localize(None)
        elif pd.api.types.is_float_dtype(s):
            out[c] = s.replace([np.inf, -np.inf], np.nan)
        elif is_text_dtype(s):
            values = s.dropna()
            if values.empty:
                continue
            if values.map(type).nunique() > 1:  # mixed types -> text
                out[c] = s.astype(object).where(s.isna(), s.astype(str))
                values = out[c].dropna()
            text = values.astype(str).str.strip()
            if text.str.fullmatch(ISO_DATE).all():  # unambiguous ISO dates only
                parsed = pd.to_datetime(out[c].astype("string").str.strip(), errors="coerce", format="mixed")
                if parsed.notna().sum() == len(values):
                    out[c] = parsed
    return out


def validate_frame(df):
    """Raise ValueError when there is nothing to analyse."""
    if df.shape[1] == 0 or len(df) == 0:
        raise ValueError("The data is empty (no rows or no columns).")
    if df.isna().all().all():
        raise ValueError("Every cell in the data is empty.")

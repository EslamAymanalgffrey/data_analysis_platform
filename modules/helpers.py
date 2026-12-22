"""Shared constants and small helpers (no Streamlit state here)."""
from datetime import datetime

import pandas as pd


MAX_SCATTER_POINTS = 20000


HISTORY_LIMIT = 10  # number of cleaning steps that can be undone


PLACEHOLDER_TOKENS = ["missing", "unknown", "unknown_category", "n/a", "na",
                      "null", "none", "nan", "-", "?", ""]


PAGES = [
    "Dashboard",
    "Data Explorer",
    "Data Cleaning",
    "Exploratory Data Analysis",
    "Visualization",
    "Data Preprocessing",
    "Export & Download",
]


def now():
    """Current time as a short string (used in operation logs)."""
    return datetime.now().strftime("%H:%M:%S")


def to_num(series):
    """Convert a series to float safely (invalid values become NaN)."""
    return pd.to_numeric(series, errors="coerce").astype("float64")


def is_text_dtype(series):
    """True for text columns in both older pandas (object) and pandas 3 (str)."""
    return series.dtype == object or pd.api.types.is_string_dtype(series)


def unique_names(names):
    """Make column names unique: a, a -> a, a_2."""
    seen, out = set(), []
    for name in names:
        new, i = name, 2
        while new in seen:
            new, i = f"{name}_{i}", i + 1
        seen.add(new)
        out.append(new)
    return out


def free_name(name, taken):
    """A column name based on `name` that does not clash with `taken`."""
    return unique_names(list(taken) + [name])[-1]

"""Data cleaning. Every function returns a NEW dataframe plus a message."""
import warnings

import numpy as np
import pandas as pd

from .data_quality import iqr_bounds
from .helpers import PLACEHOLDER_TOKENS, is_text_dtype, to_num


def handle_missing(df, cols, strategy):
    """Fill or drop missing values in the chosen columns."""
    out = df.copy()
    before = int(out[cols].isna().sum().sum())
    skipped = []
    if strategy == "Drop Missing Values":
        out = out.dropna(subset=cols)
        return out, f"Dropped {len(df) - len(out)} rows with missing values in {len(cols)} column(s)."
    for c in cols:
        if strategy in ("Mean", "Median"):
            if not pd.api.types.is_numeric_dtype(out[c]) or pd.api.types.is_bool_dtype(out[c]):
                skipped.append(c)
                continue
            value = out[c].mean() if strategy == "Mean" else out[c].median()
        else:  # Mode
            modes = out[c].mode(dropna=True)
            if modes.empty:
                skipped.append(c)
                continue
            value = modes.iloc[0]
        if pd.isna(value):  # e.g. a column that is entirely missing has no mean/median
            skipped.append(c)
            continue
        if pd.api.types.is_integer_dtype(out[c]) and strategy != "Mode":
            value = round(value)
        out[c] = out[c].fillna(value)
    after = int(out[cols].isna().sum().sum())
    msg = f"Missing values ({strategy}): filled {before - after} cell(s)."
    if skipped:
        msg += f" Skipped (not applicable): {', '.join(skipped)}."
    return out, msg


def drop_missing_columns(df):
    """Drop every column that contains at least one missing value."""
    counts = df.isna().sum()
    to_drop = counts[counts > 0].index.tolist()
    if not to_drop:
        raise ValueError("No columns contain missing values.")
    if len(to_drop) == len(df.columns):
        raise ValueError("Every column contains missing values; dropping them all would leave an empty dataset.")
    out = df.drop(columns=to_drop)
    return out, f"Dropped {len(to_drop)} column(s) containing missing values: {', '.join(to_drop)}."


def parse_custom_value(series, text):
    """Convert the text typed by the user to a value suitable for this column's type.
    Raises ValueError with a readable message when the value does not fit."""
    text = str(text).strip()
    if text == "":
        raise ValueError("the replacement value is empty")
    if pd.api.types.is_bool_dtype(series):
        mapping = {"true": True, "yes": True, "y": True, "1": True,
                   "false": False, "no": False, "n": False, "0": False}
        if text.lower() not in mapping:
            raise ValueError(f"'{text}' is not a valid Boolean (use True/False, Yes/No or 1/0)")
        return mapping[text.lower()]
    if pd.api.types.is_integer_dtype(series):
        try:
            number = float(text)
        except ValueError:
            raise ValueError(f"'{text}' is not a valid whole number")
        if not number.is_integer():
            raise ValueError(f"'{text}' has decimals but the column is an integer column")
        return int(number)
    if pd.api.types.is_numeric_dtype(series):
        try:
            number = float(text)
        except ValueError:
            raise ValueError(f"'{text}' is not a valid number")
        if not np.isfinite(number):
            raise ValueError(f"'{text}' is not a finite number")
        return number
    if pd.api.types.is_datetime64_any_dtype(series):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return pd.to_datetime(text)
        except Exception:
            raise ValueError(f"'{text}' is not a valid date")
    return text  # text / category columns accept any non-empty value


def impute_custom_value(df, cols, text):
    """Fill missing values of the selected columns with a custom value.
    All columns are validated first, so nothing changes if any column is invalid."""
    values, errors = {}, []
    for c in cols:
        try:
            values[c] = parse_custom_value(df[c], text)
        except ValueError as err:
            errors.append(f"'{c}' ({df[c].dtype}): {err}")
    if errors:
        raise ValueError("Invalid value for " + "; ".join(errors))
    out = df.copy()
    filled = 0
    for c in cols:
        n = int(out[c].isna().sum())
        if isinstance(out[c].dtype, pd.CategoricalDtype) and values[c] not in out[c].cat.categories:
            out[c] = out[c].cat.add_categories([values[c]])
        out[c] = out[c].fillna(values[c])
        filled += n
    return out, f"Custom value imputation: filled {filled} missing cell(s) in {len(cols)} column(s) with '{text.strip()}'."


def remove_duplicates(df, subset=None, keep="first"):
    """Drop duplicate rows."""
    out = df.drop_duplicates(subset=subset or None, keep=keep)
    return out, f"Removed {len(df) - len(out)} duplicate row(s)."


def convert_dtype(df, col, target, strict=False, allow_loss=False):
    """Convert one column to another type. Raises ValueError when impossible, or when
    more than 50% of the existing values would become missing (unless allow_loss is True)."""
    s = df[col]
    out = df.copy()
    if target in ("Integer", "Float"):
        conv = pd.to_numeric(s, errors="raise" if strict else "coerce")
        if target == "Integer":
            if not (conv.dropna() % 1 == 0).all():
                raise ValueError("Column has decimal values; convert to Float instead.")
            conv = conv.astype("Int64")
        else:
            conv = conv.astype("float64")
    elif target == "String (text)":
        conv = s.astype(object).where(s.isna(), s.astype(str))
    elif target == "Category":
        conv = s.astype("category")
    elif target == "Datetime":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            conv = pd.to_datetime(s, errors="raise" if strict else "coerce")
    elif target == "Boolean":
        mapping = {"true": True, "false": False, "yes": True, "no": False, "y": True,
                   "n": False, "t": True, "f": False, "1": True, "0": False}
        conv = s.astype(str).str.strip().str.lower().str.replace(r"\.0$", "", regex=True).map(mapping)
        conv = conv.where(s.notna())
        if strict and (conv.isna() & s.notna()).any():
            raise ValueError("Some values cannot be interpreted as Boolean.")
        conv = conv.astype("boolean")
    else:
        raise ValueError("Unknown target type.")
    new_missing = int(conv.isna().sum() - s.isna().sum())
    non_null = int(s.notna().sum())
    if (not allow_loss and non_null > 0 and new_missing / non_null > 0.5
            and target in ("Integer", "Float", "Datetime", "Boolean")):
        raise ValueError(
            f"converting '{col}' to {target} would turn {new_missing:,} of {non_null:,} values "
            f"({new_missing / non_null:.0%}) into missing values, so it was cancelled. "
            "Tick 'Allow conversion even if more than 50% of values become missing' to force it.")
    out[col] = conv
    msg = f"Converted '{col}' to {target}."
    if new_missing > 0:
        msg += f" {new_missing} invalid value(s) became missing."
    return out, msg


def suggest_conversions(df):
    """Automatic data-type detection: suggest better types for text columns."""
    suggestions = []
    for c in df.columns:
        s = df[c]
        if not is_text_dtype(s):
            continue
        sample = s.dropna().astype(str).head(500)
        if sample.empty:
            continue
        if pd.to_numeric(sample, errors="coerce").notna().mean() >= 0.9:
            suggestions.append({"Column": c, "Current": str(s.dtype), "Suggested": "Float"})
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parsed = pd.to_datetime(sample, errors="coerce")
        if parsed.notna().mean() >= 0.9:
            suggestions.append({"Column": c, "Current": str(s.dtype), "Suggested": "Datetime"})
    return pd.DataFrame(suggestions)


def handle_outliers(df, cols, k, action):
    """Apply an outlier-handling action using the IQR method."""
    out = df.copy()
    masks = {}
    for c in cols:
        if not pd.api.types.is_numeric_dtype(out[c]):
            continue  # IQR only applies to numerical columns
        s = to_num(out[c])
        low, high = iqr_bounds(s, k)
        if np.isnan(low):
            continue
        masks[c] = (s < low) | (s > high)
    total = int(sum(m.sum() for m in masks.values()))
    if action == "Remove rows":
        any_mask = pd.concat(masks.values(), axis=1).any(axis=1) if masks else pd.Series(False, index=out.index)
        out = out[~any_mask]
        return out, f"Removed {len(df) - len(out)} row(s) containing IQR outliers."
    for c, mask in masks.items():
        low, high = iqr_bounds(out[c], k)
        s = to_num(out[c])
        if action == "Cap (winsorize)":
            new = s.clip(low, high)  # clipping keeps existing NaN and never creates new ones
            if pd.api.types.is_integer_dtype(out[c]):
                new = new.round().astype("Int64") if str(out[c].dtype) == "Int64" else new.round().astype(out[c].dtype)
        elif action == "Replace with median":
            median = s.median()
            if pd.api.types.is_integer_dtype(out[c]):
                median = round(median)
            new = s.where(~mask, median)
        else:  # Replace with NaN
            new = s.where(~mask, np.nan)
        out[c] = new.astype(out[c].dtype) if pd.api.types.is_integer_dtype(out[c]) and action != "Replace with NaN" and new.notna().all() else new
    return out, f"Outliers handled ({action}): {total} value(s) affected."


def standardize_text(df, cols, case, placeholders_to_nan):
    """Strip spaces, unify case and turn placeholder words into real missing values."""
    out = df.copy()
    for c in cols:
        s = out[c].astype(object).where(out[c].isna(), out[c].astype(str).str.strip())
        if case == "Title Case":
            s = s.where(s.isna(), s.astype(str).str.title())
        elif case == "lowercase":
            s = s.where(s.isna(), s.astype(str).str.lower())
        elif case == "UPPERCASE":
            s = s.where(s.isna(), s.astype(str).str.upper())
        if placeholders_to_nan:
            is_placeholder = s.astype(str).str.strip().str.lower().isin(PLACEHOLDER_TOKENS) & s.notna()
            s = s.mask(is_placeholder, np.nan)
        out[c] = s
    return out, f"Standardized text in {len(cols)} column(s)."


def numbers_from_text(df, cols):
    """Remove stray characters from numeric-looking text and convert to numbers."""
    out = df.copy()
    for c in cols:
        cleaned = out[c].astype(str).str.replace(r"[^0-9.\-]", "", regex=True)
        out[c] = pd.to_numeric(cleaned.replace("", np.nan), errors="coerce")
    return out, f"Extracted numbers from text in {len(cols)} column(s)."

"""Descriptive statistics, frequency distributions, GroupBy and correlation."""
import numpy as np
import pandas as pd

from .helpers import free_name, to_num


def numeric_stats(df, cols):
    """Mean, median, mode, std, min, max (+ quartiles, skew) for numeric columns."""
    rows = []
    for c in cols:
        s = to_num(df[c]).dropna()
        mode = s.mode()
        rows.append({
            "Column": c, "Count": len(s), "Mean": s.mean(), "Median": s.median(),
            "Mode": mode.iloc[0] if len(mode) else np.nan, "Std Dev": s.std(),
            "Min": s.min(), "Q1": s.quantile(0.25), "Q3": s.quantile(0.75),
            "Max": s.max(), "Skewness": s.skew(),
        })
    return pd.DataFrame(rows).round(4)


def categorical_stats(df, cols):
    """Count, unique values and mode for categorical columns."""
    rows = []
    for c in cols:
        s = df[c].dropna()
        vc = s.astype(str).value_counts()
        rows.append({
            "Column": c, "Count": len(s), "Unique": s.nunique(),
            "Mode": vc.index[0] if len(vc) else None,
            "Mode Frequency": int(vc.iloc[0]) if len(vc) else 0,
            "Mode %": round(vc.iloc[0] / len(s) * 100, 2) if len(vc) else 0,
        })
    return pd.DataFrame(rows)


def frequency_table(series, bins=None):
    """Frequency distribution. Missing values are excluded (report them separately).

    Numeric/datetime values and intervals are listed in ascending order; categories
    by descending frequency. Cumulative figures follow the displayed order.
    """
    columns = ["Value", "Frequency", "Percent", "Cumulative Frequency", "Cumulative %"]
    s = series.dropna()
    numeric = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
    if numeric:
        s = to_num(s)
        s = s[np.isfinite(s)]
    if s.empty:
        return pd.DataFrame(columns=columns)
    if numeric and bins:
        counts = pd.cut(s, bins=bins).value_counts(sort=False)  # ascending intervals
    elif numeric or pd.api.types.is_datetime64_any_dtype(s):
        counts = s.value_counts().sort_index()
    else:
        counts = s.astype(str).value_counts()  # descending frequency
    out = pd.DataFrame({"Value": counts.index.astype(str), "Frequency": counts.to_numpy()})
    total = out["Frequency"].sum()
    out["Percent"] = (out["Frequency"] / total * 100).round(2)
    out["Cumulative Frequency"] = out["Frequency"].cumsum()
    out["Cumulative %"] = (out["Cumulative Frequency"] / total * 100).round(2)
    return out


def group_and_aggregate(df, groups, values, aggs):
    """GroupBy with optional aggregations; safe against column-name clashes."""
    grouped = df.groupby(groups, dropna=False, observed=True)
    if not values:
        return grouped.size().reset_index(name=free_name("count", groups))
    result = grouped[values].agg(aggs)
    names = [f"{v} ({a})" for v, a in result.columns]
    result.columns = [free_name(n, groups) for n in names]
    return result.reset_index().round(4)


def top_correlations(corr, n=10):
    """Strongest pairs from a correlation matrix."""
    pairs = []
    cols = list(corr.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            value = corr.iloc[i, j]
            if pd.notna(value):
                pairs.append((cols[i], cols[j], round(float(value), 4)))
    out = pd.DataFrame(pairs, columns=["Column A", "Column B", "Correlation"])
    if out.empty:
        return out
    return out.reindex(out["Correlation"].abs().sort_values(ascending=False).index).head(n).reset_index(drop=True)


def cramers_v(a, b):
    """Association strength between two categorical columns (0..1)."""
    table = pd.crosstab(a, b)
    if table.shape[0] < 2 or table.shape[1] < 2:
        return np.nan
    observed = table.values.astype(float)
    expected = observed.sum(1, keepdims=True) @ observed.sum(0, keepdims=True) / observed.sum()
    chi2 = ((observed - expected) ** 2 / expected).sum()
    n = observed.sum()
    return float(np.sqrt(chi2 / (n * (min(table.shape) - 1))))

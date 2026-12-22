"""Quality metrics, IQR fences and the automatic data-quality report."""
import numpy as np
import pandas as pd

from .data_validation import is_identifier, split_columns
from .helpers import to_num


def iqr_bounds(series, k=1.5):
    """Lower/upper fences of the IQR method."""
    s = to_num(series).dropna()
    if s.empty:
        return np.nan, np.nan
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    return q1 - k * iqr, q3 + k * iqr


def outlier_table(df, cols, k=1.5):
    """Count IQR outliers for each numeric column."""
    rows = []
    for c in cols:
        s = to_num(df[c])
        low, high = iqr_bounds(s, k)
        if np.isnan(low):
            continue
        n_out = int(((s < low) | (s > high)).sum())
        rows.append({"Column": c, "Lower Bound": round(low, 4), "Upper Bound": round(high, 4),
                     "Outliers": n_out,
                     "Outliers %": round(n_out / max(s.notna().sum(), 1) * 100, 2)})
    return pd.DataFrame(rows)


def quality_report(df):
    """Automatic data-quality report with a simple 0-100 score."""
    numeric, categorical, _ = split_columns(df)
    cells = df.shape[0] * df.shape[1]
    missing = int(df.isna().sum().sum())
    missing_pct = missing / cells * 100 if cells else 0
    dups = int(df.duplicated().sum())
    dup_pct = dups / len(df) * 100 if len(df) else 0
    constant = [c for c in df.columns if df[c].nunique(dropna=True) <= 1]
    id_like = [c for c in df.columns if is_identifier(df[c], c)]
    high_card = [c for c in categorical if df[c].nunique() > 50 and c not in id_like]
    out_tab = outlier_table(df, numeric)
    outliers = int(out_tab["Outliers"].sum()) if not out_tab.empty else 0

    penalty = min(40, missing_pct * 2) + min(20, dup_pct * 2) + min(15, len(constant) * 5)
    issues = []
    if missing:
        issues.append(f"{missing:,} missing cells ({missing_pct:.2f}%).")
    if dups:
        issues.append(f"{dups:,} duplicate rows ({dup_pct:.2f}%).")
    if constant:
        issues.append(f"Constant columns (no information): {', '.join(map(str, constant))}.")
    if id_like:
        issues.append(f"Identifier-like columns (excluded from scaling by default): {', '.join(id_like)}.")
    if high_card:
        issues.append(f"High-cardinality text columns (>50 unique values): {', '.join(high_card)}.")
    if outliers:
        issues.append(f"{outliers:,} IQR outliers across numeric columns.")
    return {
        "rows": len(df), "cols": df.shape[1], "numeric": len(numeric),
        "categorical": len(categorical), "missing": missing, "missing_pct": missing_pct,
        "duplicates": dups, "constant": constant, "id_like": id_like,
        "outliers": outliers, "score": round(max(0, 100 - penalty), 1), "issues": issues,
    }

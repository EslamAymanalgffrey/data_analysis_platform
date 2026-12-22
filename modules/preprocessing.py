"""Label encoding, one-hot encoding, StandardScaler and MinMaxScaler."""
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler

from .helpers import free_name, to_num, unique_names

MAX_ONE_HOT_COLUMNS = 500


def label_encode(df, cols, replace):
    """Label-encode columns. Returns new df, message and mappings."""
    out = df.copy()
    maps = {}
    for c in cols:
        mask = out[c].notna()
        enc = LabelEncoder()
        values = pd.Series(pd.NA, index=out.index, dtype="Int64")
        values[mask] = enc.fit_transform(out.loc[mask, c].astype(str))
        maps[c] = {str(cls): int(i) for i, cls in enumerate(enc.classes_)}
        out[c if replace else free_name(f"{c}_label", out.columns)] = values
    return out, f"Label encoded {len(cols)} column(s).", maps


def one_hot_encode(df, cols, drop_first):
    """One-hot encode columns (missing values get all-zero rows)."""
    new_count = sum(df[c].nunique() for c in cols)
    if new_count > MAX_ONE_HOT_COLUMNS:
        raise ValueError(f"This would create about {new_count:,} columns (limit {MAX_ONE_HOT_COLUMNS:,}). "
                         "Use label encoding for high-cardinality columns.")
    out = pd.get_dummies(df, columns=cols, drop_first=drop_first, dtype=int)
    out.columns = unique_names([str(c) for c in out.columns])
    return out, f"One-hot encoded {len(cols)} column(s) -> {out.shape[1] - df.shape[1] + len(cols)} new columns."


def scale_columns(df, cols, method, replace):
    """Apply StandardScaler or MinMaxScaler to numeric columns."""
    out = df.copy()
    valid, skipped = [], []
    for c in cols:
        values = to_num(out[c])
        if values.notna().sum() == 0:
            skipped.append(f"{c} (all values missing)")
        elif values.nunique() <= 1:
            skipped.append(f"{c} (constant column)")
        else:
            valid.append(c)
    if not valid:
        raise ValueError("No column could be scaled. Skipped: " + "; ".join(skipped) + ".")
    scaler = StandardScaler() if method == "StandardScaler" else MinMaxScaler()
    scaled = scaler.fit_transform(out[valid].apply(to_num))
    for i, c in enumerate(valid):
        out[c if replace else f"{c}_scaled"] = scaled[:, i]
    msg = f"{method} applied to {len(valid)} column(s)."
    if skipped:
        msg += " Skipped: " + "; ".join(skipped) + "."
    return out, msg

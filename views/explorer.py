"""Data Explorer page (previews, column types, statistics, filters, workbook)."""
import pandas as pd
import streamlit as st

from modules.data_validation import column_summary, split_columns
from modules.eda import categorical_stats
from modules.export_manager import df_to_csv_bytes
from modules.helpers import to_num
from modules.session_manager import active_df, current_source
from .ui import show_df
from .workbook import show_workbook


def build_filter_mask(df):
    """Advanced interactive filtering widgets -> boolean mask."""
    numeric, categorical, dts = split_columns(df)
    chosen = st.multiselect("Columns to filter on", list(df.columns), key="flt_cols")
    mask = pd.Series(True, index=df.index)
    include_na = st.checkbox("Keep rows with missing values in filtered columns", True, key="flt_na")
    for c in chosen:
        s = df[c]
        if c in numeric:
            vals = to_num(s).dropna()
            if vals.empty or vals.min() == vals.max():
                st.info(f"'{c}' has no range to filter.")
                continue
            integer = pd.api.types.is_integer_dtype(s)
            lo, hi = (int(vals.min()), int(vals.max())) if integer else (float(vals.min()), float(vals.max()))
            lo, hi = sorted((lo, hi))  # the slider range must always be ascending
            a, b = st.slider(c, lo, hi, (lo, hi), key=f"flt_{c}")
            m = to_num(s).between(a, b)
        elif c in dts:
            vals = s.dropna()
            if vals.empty:
                continue
            picked = st.date_input(c, (vals.min().date(), vals.max().date()), key=f"flt_{c}")
            if len(picked) != 2:  # the user has chosen only the start date so far
                continue
            end = pd.Timestamp(picked[1]) + pd.Timedelta(days=1)  # include the whole last day
            m = (s >= pd.Timestamp(picked[0])) & (s < end)
        else:
            options = s.dropna().astype(str).unique().tolist()
            if len(options) > 200:
                text = st.text_input(f"{c} contains", key=f"flt_{c}")
                m = s.astype(str).str.contains(text, case=False, na=False) if text else pd.Series(True, index=df.index)
            else:
                picked = st.multiselect(c, sorted(options), key=f"flt_{c}")
                m = s.astype(str).isin(picked) if picked else pd.Series(True, index=df.index)
        m = m | s.isna() if include_na else m & s.notna()
        mask &= m
    return mask


def page_explorer():
    st.header("🔎 Data Explorer")
    df = active_df()
    st.caption(f"Showing: **{current_source()}** data")
    numeric, categorical, dts = split_columns(df)

    c = st.columns(4)
    c[0].metric("Rows", f"{df.shape[0]:,}")
    c[1].metric("Columns", df.shape[1])
    c[2].metric("Numerical columns", len(numeric))
    c[3].metric("Categorical columns", len(categorical))

    tabs = st.tabs(["Preview", "Columns & Types", "Descriptive Statistics", "Filter"]
                   + (["Workbook"] if st.session_state.workbook else []))
    with tabs[0]:
        n = st.slider("Rows to display", 1, min(100, len(df)), min(5, len(df)), key="exp_n") if len(df) > 1 else 1
        st.subheader("First rows")
        show_df(df.head(n))
        st.subheader("Last rows")
        show_df(df.tail(n))
    with tabs[1]:
        show_df(column_summary(df), hide_index=True)
        a, b = st.columns(2)
        a.markdown("**Numerical columns**")
        a.write(", ".join(numeric) or "None")
        b.markdown("**Categorical columns**")
        b.write(", ".join(categorical + dts) or "None")
    with tabs[2]:
        if numeric:
            st.subheader("Numerical columns")
            show_df(df[numeric].describe().T.round(4))
        else:
            st.info("This dataset has no numerical columns.")
        if categorical:
            st.subheader("Categorical columns")
            show_df(categorical_stats(df, categorical), hide_index=True)
        else:
            st.info("This dataset has no categorical columns.")
    with tabs[3]:
        mask = build_filter_mask(df)
        filtered = df[mask]
        st.success(f"{len(filtered):,} of {len(df):,} rows match the filters.")
        show_df(filtered.head(500))
        st.download_button("Download filtered rows (CSV)", df_to_csv_bytes(filtered),
                           "filtered_data.csv", "text/csv")
    if st.session_state.workbook:
        with tabs[4]:
            show_workbook(st.session_state.workbook, st.session_state.sheet_name)

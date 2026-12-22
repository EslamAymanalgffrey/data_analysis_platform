"""Dashboard page."""
import pandas as pd
import plotly.express as px
import streamlit as st

from modules.data_quality import quality_report
from modules.data_validation import missing_table
from modules.session_manager import active_df, current_source, show_flash
from .ui import show_df


def page_dashboard():
    st.header("📊 Dashboard")
    show_flash()
    df = active_df()
    q = quality_report(df)
    st.caption(f"Showing: **{current_source()}** data")

    c = st.columns(6)
    c[0].metric("Rows", f"{q['rows']:,}")
    c[1].metric("Columns", q["cols"])
    c[2].metric("Numerical", q["numeric"])
    c[3].metric("Categorical", q["categorical"])
    c[4].metric("Missing cells", f"{q['missing']:,}")
    c[5].metric("Duplicate rows", f"{q['duplicates']:,}")

    st.subheader("Automatic Data Quality Report")
    left, right = st.columns([1, 2])
    left.metric("Quality score", f"{q['score']} / 100")
    left.progress(int(q["score"]))
    left.caption("Score = 100 minus penalties for missing cells, duplicate rows and constant columns.")
    with right:
        if q["issues"]:
            for issue in q["issues"]:
                st.warning(issue)
        else:
            st.success("No data-quality issues detected.")

    col1, col2 = st.columns(2)
    with col1:
        types = pd.DataFrame({"Kind": ["Numerical", "Categorical"],
                              "Columns": [q["numeric"], q["categorical"]]})
        types = types[types["Columns"] > 0]
        st.plotly_chart(px.pie(types, names="Kind", values="Columns", title="Column types"))
    with col2:
        miss = missing_table(df)
        miss = miss[miss["Missing"] > 0]
        n_missing_cols = len(miss)
        miss = miss.head(15)
        if miss.empty:
            st.info("No missing values in this dataset.")
        else:
            st.plotly_chart(px.bar(miss, x="Column", y="Missing", title=(f"Missing values per column ({n_missing_cols} column(s) affected)" if n_missing_cols <= 15 else f"Missing values per column (top 15 of {n_missing_cols})")))

    st.subheader("Original vs Cleaned")
    o, cl = st.session_state.orig, st.session_state.clean
    comp = pd.DataFrame({
        "Dataset": ["Original", "Cleaned"],
        "Rows": [len(o), len(cl)], "Columns": [o.shape[1], cl.shape[1]],
        "Missing cells": [int(o.isna().sum().sum()), int(cl.isna().sum().sum())],
        "Duplicate rows": [int(o.duplicated().sum()), int(cl.duplicated().sum())],
    })
    show_df(comp, hide_index=True)

    if st.session_state.clean_log or st.session_state.prep_log:
        with st.expander("Operation log"):
            for x in st.session_state.clean_log:
                st.write("🧹 " + x)
            for x in st.session_state.prep_log:
                st.write("⚙️ " + x)

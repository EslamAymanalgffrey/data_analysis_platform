"""Exploratory Data Analysis page."""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from modules.data_validation import split_columns
from modules.eda import (categorical_stats, cramers_v, frequency_table, group_and_aggregate,
                         numeric_stats, top_correlations)
from modules.helpers import MAX_SCATTER_POINTS, to_num
from modules.session_manager import active_df, current_source, save_table
from .ui import show_df


def page_eda():
    st.header("📈 Exploratory Data Analysis")
    df = active_df()
    st.caption(f"Showing: **{current_source()}** data")
    numeric, categorical, dts = split_columns(df)
    all_cols = list(df.columns)

    tabs = st.tabs(["Descriptive Statistics", "Frequency Distribution", "GroupBy & Aggregation",
                    "Correlation", "Relationships"])

    with tabs[0]:
        ncols = st.multiselect("Numerical columns", numeric, default=numeric[:10], key="eda_num")
        if ncols:
            show_df(numeric_stats(df, ncols), hide_index=True)
        elif not numeric:
            st.info("No numerical columns in this dataset.")
        ccols = st.multiselect("Categorical columns", categorical, default=categorical[:10], key="eda_cat")
        if ccols:
            show_df(categorical_stats(df, ccols), hide_index=True)
        elif not categorical:
            st.info("No categorical columns in this dataset.")

    with tabs[1]:
        col = st.selectbox("Column", all_cols, key="fq_col")
        bins = None
        if col in numeric and df[col].nunique() > 20:
            bins = st.slider("Number of bins", 3, 50, 10, key="fq_bins")
        table = frequency_table(df[col], bins)
        st.caption(f"Missing values excluded from percentages: {int(df[col].isna().sum()):,}")
        if table.empty:
            st.warning("This column has no values.")
        else:
            top_n = st.slider("Rows to show", 1, min(100, len(table)), min(50 if bins else 20, len(table)), key="fq_top") \
                if len(table) > 1 else 1
            show_df(table.head(top_n), hide_index=True)
            fig = px.bar(table.head(top_n), x="Value", y="Frequency", title=f"Frequency distribution of {col}")
            st.plotly_chart(fig)

    with tabs[2]:
        group_options = categorical + [c for c in numeric if df[c].nunique() <= 30] + dts
        groups = st.multiselect("Group by", group_options, key="gb_groups")
        value_options = [c for c in numeric if c not in groups]
        values = st.multiselect("Value columns", value_options, key="gb_vals")
        aggs = st.multiselect("Aggregation functions",
                              ["count", "mean", "median", "sum", "min", "max", "std", "nunique"],
                              default=["count", "mean"], key="gb_aggs")
        if not groups:
            st.info("Choose at least one column to group by.")
        elif not values:
            result = group_and_aggregate(df, groups, [], [])
            show_df(result, hide_index=True)
            save_table("GroupBy " + ", ".join(groups), result)
        elif not aggs:
            st.info("Choose at least one aggregation function.")
        else:
            try:
                result = group_and_aggregate(df, groups, values, aggs)
                show_df(result, hide_index=True)
                save_table("GroupBy " + ", ".join(groups), result)
                if len(groups) == 1 and len(result) <= 60:
                    ycol = result.columns[len(groups)]
                    st.plotly_chart(px.bar(result, x=groups[0], y=ycol, title=f"{ycol} by {groups[0]}"))
            except Exception as err:
                st.error(f"Could not compute the aggregation: {err}")

    with tabs[3]:
        if len(numeric) < 2:
            st.info("At least two numerical columns are required for correlation analysis.")
        else:
            cols = st.multiselect("Columns", numeric, default=numeric[:15], key="cr_cols")
            method = st.selectbox("Method", ["pearson", "spearman", "kendall"], key="cr_method")
            if len(cols) < 2:
                st.warning("Select at least two columns.")
            else:
                corr = df[cols].apply(to_num).corr(method=method)
                show_df(corr.round(3))
                fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                                title=f"Correlation matrix ({method})", aspect="auto")
                st.plotly_chart(fig)
                top = top_correlations(corr, 10)
                st.subheader("Strongest relationships")
                show_df(top, hide_index=True)
                save_table(f"Correlation ({method})", top)

    with tabs[4]:
        if len(all_cols) < 2:
            st.info("At least two columns are required.")
        else:
            a = st.selectbox("Column A", all_cols, key="rel_a")
            b = st.selectbox("Column B", [c for c in all_cols if c != a], key="rel_b")
            a_num, b_num = a in numeric, b in numeric
            try:
                if a_num and b_num:
                    d = df[[a, b]].apply(to_num).dropna()
                    if len(d) < 3:
                        st.warning("Not enough complete rows.")
                    else:
                        c1, c2 = st.columns(2)
                        c1.metric("Pearson correlation", f"{d[a].corr(d[b]):.4f}")
                        c2.metric("Spearman correlation", f"{d[a].corr(d[b], method='spearman'):.4f}")
                        st.plotly_chart(px.scatter(d.head(MAX_SCATTER_POINTS), x=a, y=b, title=f"{a} vs {b}"))
                elif a_num != b_num:
                    num_col, cat_col = (a, b) if a_num else (b, a)
                    if df[cat_col].nunique() > 50:
                        st.warning(f"'{cat_col}' has too many categories ({df[cat_col].nunique()}) to compare.")
                    else:
                        stats = df.groupby(cat_col)[num_col].agg(["count", "mean", "median", "std", "min", "max"]).round(4).reset_index()
                        show_df(stats, hide_index=True)
                        st.plotly_chart(px.box(df, x=cat_col, y=num_col, title=f"{num_col} by {cat_col}"))
                else:
                    if df[a].nunique() > 50 or df[b].nunique() > 50:
                        st.warning("Too many categories for a contingency table (limit: 50 per column).")
                    else:
                        table = pd.crosstab(df[a], df[b])
                        show_df(table)
                        v = cramers_v(df[a], df[b])
                        st.metric("Cramér's V (association 0-1)", "n/a" if np.isnan(v) else f"{v:.4f}")
                        st.plotly_chart(px.imshow(table, text_auto=True, title=f"{a} vs {b}", aspect="auto", color_continuous_scale="Blues"))
            except Exception as err:
                st.error(f"Could not analyse this pair: {err}")

"""Visualization page: collects the user's choices and shows the chart."""
import streamlit as st

from modules import visualization as viz
from modules.data_validation import low_cardinality_columns, split_columns
from modules.export_manager import fig_to_html_bytes, fig_to_png_bytes, safe_filename
from modules.helpers import MAX_SCATTER_POINTS
from modules.session_manager import (active_df, current_source, get_artifact, save_figure,
                                     set_artifact)


def page_visualization():
    st.header("🎨 Data Visualization")
    df = active_df()
    st.caption(f"Showing: **{current_source()}** data")
    numeric, categorical, dts = split_columns(df)
    grouping = low_cardinality_columns(df, categorical + [c for c in numeric], 30)
    cat_like = categorical + [c for c in numeric if df[c].nunique() <= 30]

    kind = st.selectbox("Chart type", viz.CHART_TYPES, key="viz_kind")
    custom_title = st.text_input("Chart title (optional)", key="viz_title")
    fig, title = None, ""

    try:
        if kind == "Histogram":
            if not numeric:
                st.warning("A histogram needs at least one numerical column.")
            else:
                col = st.selectbox("Numerical column", numeric, key="h_col")
                bins = st.slider("Bins", 5, 100, 30, key="h_bins")
                color = st.selectbox("Colour by (optional)", [None] + [c for c in grouping if c != col], key="h_color")
                marginal = st.selectbox("Marginal plot", [None, "box", "violin", "rug"], key="h_marg")
                title = custom_title or f"Distribution of {col}"
                fig = viz.histogram(df, col, bins, color, marginal, title)
        elif kind == "Bar Chart":
            if not cat_like:
                st.warning("A bar chart needs a categorical (or low-cardinality) column.")
            else:
                x = st.selectbox("Category column (X)", cat_like, key="b_x")
                y = st.selectbox("Value (Y)", [None] + [c for c in numeric if c != x], key="b_y",
                                 format_func=lambda c: "Count of rows" if c is None else c)
                agg = st.selectbox("Aggregation", ["mean", "sum", "median", "min", "max"], key="b_agg") \
                    if y is not None else "mean"
                top_n = st.slider("Top categories", 3, 50, 15, key="b_top")
                horizontal = st.checkbox("Horizontal bars", key="b_h")
                fig, default = viz.bar_chart(df, x, y, agg, top_n, horizontal, custom_title)
                title = custom_title or default
        elif kind == "Pie Chart":
            if not cat_like:
                st.warning("A pie chart needs a categorical (or low-cardinality) column.")
            else:
                col = st.selectbox("Category column", cat_like, key="p_col")
                top_n = st.slider("Top categories", 2, 15, 8, key="p_top")
                weight = st.selectbox("Slice size", [None] + [c for c in numeric if c != col], key="p_w",
                                      format_func=lambda c: "Count of rows" if c is None else c)
                title = custom_title or f"Share of {col}"
                fig = viz.pie_chart(df, col, weight, top_n, title)
        elif kind == "Box Plot":
            if not numeric:
                st.warning("A box plot needs at least one numerical column.")
            else:
                y = st.selectbox("Numerical column (Y)", numeric, key="bx_y")
                x = st.selectbox("Group by (optional)", [None] + [c for c in cat_like if c != y], key="bx_x")
                title = custom_title or f"Box plot of {y}" + (f" by {x}" if x else "")
                fig = viz.box_plot(df, y, x, title)
        elif kind == "Scatter Plot":
            if len(numeric) < 2:
                st.warning("A scatter plot needs at least two numerical columns.")
            else:
                x = st.selectbox("X axis", numeric, key="s_x")
                y = st.selectbox("Y axis", [c for c in numeric if c != x], key="s_y")
                color = st.selectbox("Colour by (optional)", [None] + [c for c in grouping if c not in (x, y)], key="s_c")
                if len(df) > MAX_SCATTER_POINTS:
                    st.info(f"Showing a random sample of {MAX_SCATTER_POINTS:,} points for speed.")
                title = custom_title or f"{y} vs {x}"
                fig = viz.scatter_plot(df, x, y, color, MAX_SCATTER_POINTS, title)
        elif kind == "Line Chart":
            x_opts = dts + numeric + categorical
            if not numeric:
                st.warning("A line chart needs at least one numerical column for the Y axis.")
            else:
                x = st.selectbox("X axis", x_opts, key="l_x")
                y_opts = [c for c in numeric if c != x]
                ys = st.multiselect("Y axis (one or more)", y_opts, default=y_opts[:1], key="l_y")
                agg = st.selectbox("If X repeats, aggregate with", ["mean", "sum", "median", "none"], key="l_agg")
                if not ys:
                    st.info("Select at least one Y column.")
                else:
                    title = custom_title or f"{', '.join(ys)} over {x}"
                    fig = viz.line_chart(df, x, ys, agg, title)
        else:  # Correlation Heatmap
            if len(numeric) < 2:
                st.warning("A correlation heatmap needs at least two numerical columns.")
            else:
                cols = st.multiselect("Columns", numeric, default=numeric[:15], key="hm_cols")
                method = st.selectbox("Method", ["pearson", "spearman", "kendall"], key="hm_m")
                if len(cols) < 2:
                    st.info("Select at least two columns.")
                else:
                    title = custom_title or f"Correlation heatmap ({method})"
                    fig = viz.correlation_heatmap(df, cols, method, title)
    except Exception as err:
        st.error(f"This chart cannot be created with the current selection: {err}")
        fig = None

    if fig is not None:
        fig.update_layout(template="plotly_white")
        st.plotly_chart(fig)
        c1, c2, c3 = st.columns(3)
        if c1.button("💾 Save chart to report"):
            save_figure(title, fig)
            st.success(f"Saved '{title}'. It will be included in the Export page.")
        c2.download_button("⬇ Download (interactive HTML)", fig_to_html_bytes(fig),
                           f"{safe_filename(kind.lower())}.html", "text/html")
        # The PNG is tied to this exact chart, so another chart's image is never offered.
        png_key = "png_" + str(hash(fig.to_json()))
        if c3.button("Prepare PNG download"):
            png = fig_to_png_bytes(fig)
            if png:
                set_artifact(png_key, png)
            else:
                st.warning("PNG export needs 'kaleido' and Chrome/Chromium. The HTML download works without it.")
        if get_artifact(png_key):
            st.download_button("⬇ Download PNG", get_artifact(png_key), f"{safe_filename(title)}.png", "image/png")

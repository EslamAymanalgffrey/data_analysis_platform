"""Data Preprocessing page."""
import pandas as pd
import streamlit as st

from modules.data_cleaning import handle_missing
from modules.data_validation import column_summary, is_identifier, missing_table, split_columns
from modules.helpers import to_num
from modules.preprocessing import label_encode, one_hot_encode, scale_columns
from modules.session_manager import commit_processed, show_flash, start_preprocessing
from .ui import show_df


def show_last_operation(proc):
    """Confirm the last preprocessing step; after scaling, also summarise the scaled columns."""
    entry = st.session_state.prep_log[-1]
    st.success(f"Last operation: {entry}")
    info = st.session_state.last_scaling
    if not info or info["entry"] != entry:
        return  # the last step was not a scaling step
    values = proc[info["cols"]].apply(to_num)
    check = pd.DataFrame({
        "Column": info["cols"],
        "Data Type": [str(proc[c].dtype) for c in info["cols"]],
        "Min": values.min().to_numpy(),
        "Max": values.max().to_numpy(),
        "Mean": values.mean().to_numpy(),
        "Std": values.std(ddof=0).to_numpy(),
    }).round(4)
    st.caption("Scaling check (all rows). Expected: MinMaxScaler gives Min 0 and Max 1; "
               "StandardScaler gives Mean 0 and Std 1.")
    show_df(check, hide_index=True)


def page_preprocessing():
    st.header("⚙️ Data Preprocessing")
    show_flash()
    proc = st.session_state.processed

    st.info("Preprocessing starts from the **cleaned** dataset and is stored separately. "
            "Neither the original nor the cleaned data is changed.")
    c1, c2 = st.columns(2)
    if c1.button("▶ Start / restart from cleaned data"):
        start_preprocessing()
    if proc is None:
        st.warning("Press **Start** to create the preprocessing workspace.")
        return
    c2.metric("Preprocessed shape", f"{proc.shape[0]:,} x {proc.shape[1]}")

    numeric, categorical, _ = split_columns(proc)
    tabs = st.tabs(["Missing Data", "Label Encoding", "One-Hot Encoding", "StandardScaler", "MinMaxScaler"])

    with tabs[0]:
        table = missing_table(proc)
        with_missing = table[table["Missing"] > 0]["Column"].tolist()
        if not with_missing:
            st.success("No missing values in the preprocessed data.")
        else:
            show_df(table[table["Missing"] > 0], hide_index=True)
            cols = st.multiselect("Columns", with_missing, default=with_missing, key="pp_mv_cols")
            strat = st.selectbox("Strategy", ["Mean", "Median", "Mode", "Drop Missing Values"], key="pp_mv_s")
            if st.button("Apply", key="pp_mv_b"):
                if cols:
                    new, msg = handle_missing(proc, cols, strat)
                    commit_processed(new, msg)
                else:
                    st.warning("Select at least one column.")

    with tabs[1]:
        cands = [c for c in categorical if c in proc.columns]
        if not cands:
            st.info("No categorical columns available.")
        else:
            cols = st.multiselect("Columns to label-encode", cands, key="pp_le_cols")
            replace = st.checkbox("Replace original columns (otherwise add '_label' columns)", True, key="pp_le_r")
            if st.button("Apply label encoding"):
                if cols:
                    new, msg, maps = label_encode(proc, cols, replace)
                    commit_processed(new, msg, mappings=maps)
                else:
                    st.warning("Select at least one column.")
        if st.session_state.encoding_maps:
            with st.expander("Encoding mappings"):
                for col, mapping in st.session_state.encoding_maps.items():
                    st.write(f"**{col}**")
                    show_df(pd.DataFrame({"Category": list(mapping), "Code": list(mapping.values())}), hide_index=True)

    with tabs[2]:
        cands = [c for c in categorical if c in proc.columns]
        if not cands:
            st.info("No categorical columns available.")
        else:
            cols = st.multiselect("Columns to one-hot encode", cands, key="pp_oh_cols")
            drop_first = st.checkbox("Drop first category (avoid dummy-variable trap)", True, key="pp_oh_d")
            wide = [c for c in cols if proc[c].nunique() > 50]
            if wide:
                st.warning(f"High-cardinality columns will create many new columns: {', '.join(wide)}")
            if st.button("Apply one-hot encoding"):
                if cols:
                    try:
                        new, msg = one_hot_encode(proc, cols, drop_first)
                        commit_processed(new, msg)
                    except ValueError as err:
                        st.error(str(err))
                else:
                    st.warning("Select at least one column.")

    for tab, method, key in ((tabs[3], "StandardScaler", "std"), (tabs[4], "MinMaxScaler", "mm")):
        with tab:
            safe = [c for c in numeric if c in proc.columns and not is_identifier(proc[c], c)]
            skipped = [c for c in numeric if c not in safe]
            if skipped:
                st.caption(f"Identifier-like columns hidden by default: {', '.join(skipped)}")
            show_ids = st.checkbox("Allow identifier-like columns", key=f"pp_{key}_ids") if skipped else False
            options = numeric if show_ids else safe
            if not options:
                st.info("No suitable numerical columns available for scaling.")
            else:
                cols = st.multiselect("Columns to scale", options, default=options, key=f"pp_{key}_cols")
                replace = st.checkbox("Replace original columns (otherwise add '_scaled' columns)", True,
                                      key=f"pp_{key}_r")
                if st.button(f"Apply {method}", key=f"pp_{key}_b"):
                    if cols:
                        try:
                            new, msg = scale_columns(proc, cols, method, replace)
                            # Same rule as scale_columns: empty/constant columns are skipped.
                            scaled_cols = [c if replace else f"{c}_scaled" for c in cols
                                           if to_num(proc[c]).nunique() > 1]
                            commit_processed(new, msg, scaled_cols)
                        except ValueError as err:
                            st.warning(f"Scaling not applied: {err}")
                    else:
                        st.warning("Select at least one column.")

    st.subheader("Preprocessed dataset")
    if st.session_state.prep_log:
        show_last_operation(proc)
    show_df(proc.head(100))
    with st.expander("Data types of preprocessed columns"):
        show_df(column_summary(proc), hide_index=True)
    if st.session_state.prep_log:
        with st.expander("Preprocessing log"):
            for x in st.session_state.prep_log:
                st.write("• " + x)

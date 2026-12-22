"""Data Cleaning page."""
import streamlit as st

from modules.data_cleaning import (convert_dtype, drop_missing_columns, handle_missing, handle_outliers,
                                   impute_custom_value, numbers_from_text, remove_duplicates,
                                   standardize_text, suggest_conversions)
from modules.data_quality import outlier_table
from modules.data_validation import missing_table, split_columns
from modules.helpers import is_text_dtype
from modules.session_manager import apply_clean, reset_clean, show_flash, undo_clean
from .ui import show_df


def page_cleaning():
    st.header("🧹 Data Cleaning")
    show_flash()
    st.info("Operations are applied to a **copy** of the data (the cleaned dataset). "
            "The original upload is never modified.")
    clean = st.session_state.clean
    numeric, categorical, _ = split_columns(clean)

    top = st.columns(5)
    top[0].metric("Rows", f"{len(clean):,}")
    top[1].metric("Missing cells", f"{int(clean.isna().sum().sum()):,}")
    top[2].metric("Duplicate rows", f"{int(clean.duplicated().sum()):,}")
    if top[3].button("↩ Reset to original data"):
        reset_clean()
    if top[4].button("⟲ Undo last step", disabled=not st.session_state.clean_history):
        undo_clean()

    tabs = st.tabs(["Missing Values", "Duplicates", "Data Types", "Outliers (IQR)", "Text & Numbers"])

    with tabs[0]:
        table = missing_table(clean)
        show_df(table, hide_index=True)
        with_missing = table[table["Missing"] > 0]["Column"].tolist()
        if not with_missing:
            st.success("No missing values detected.")
        else:
            cols = st.multiselect("Columns to handle", with_missing, default=with_missing, key="mv_cols")
            strategy = st.selectbox("Strategy", ["Mean", "Median", "Mode", "Drop Missing Values",
                                                 "Custom Value Imputation"], key="mv_strat")
            st.caption("Mean/Median only apply to numerical columns; Mode works for any column.")
            custom_text = ""
            if strategy == "Custom Value Imputation":
                custom_text = st.text_input("Replacement value", key="mv_custom",
                                            help="Checked against each selected column's data type.")
            if st.button("Apply missing-value strategy"):
                if not cols:
                    st.warning("Select at least one column.")
                elif strategy == "Custom Value Imputation":
                    try:
                        new, msg = impute_custom_value(clean, cols, custom_text)
                        apply_clean(new, msg)
                    except ValueError as err:
                        st.error(f"Could not apply custom value: {err}")
                else:
                    new, msg = handle_missing(clean, cols, strategy)
                    apply_clean(new, msg)

        st.divider()
        st.subheader("Drop columns containing missing values")
        if not with_missing:
            st.info("No columns contain missing values, so there is nothing to drop.")
        else:
            show_df(table[table["Missing"] > 0][["Column", "Missing"]], hide_index=True)
            st.caption(f"{len(with_missing)} column(s) contain missing values. "
                       "This is applied to the cleaned dataset only.")
            if st.button("Drop all columns with missing values"):
                try:
                    new, msg = drop_missing_columns(clean)
                    apply_clean(new, msg)
                except ValueError as err:
                    st.error(f"Could not drop columns: {err}")

    with tabs[1]:
        dups = int(clean.duplicated().sum())
        st.metric("Duplicate rows", dups)
        subset = st.multiselect("Only compare these columns (empty = all columns)", list(clean.columns), key="dup_cols")
        keep = st.selectbox("Keep", ["first", "last"], key="dup_keep")
        count = int(clean.duplicated(subset=subset or None).sum())
        st.write(f"Duplicates with this selection: **{count}**")
        if count and count / len(clean) > 0.5:
            st.warning(f"Removing these duplicates would delete {count:,} of {len(clean):,} rows "
                       f"({count / len(clean):.0%}). Check the selected columns before continuing "
                       "(you can undo this step).")
        if count and st.button("Remove duplicate rows"):
            new, msg = remove_duplicates(clean, subset, keep)
            apply_clean(new, msg)
        elif not count:
            st.success("No duplicates found.")

    with tabs[2]:
        st.subheader("Automatic type detection")
        sugg = suggest_conversions(clean)
        if sugg.empty:
            st.success("No obvious type problems detected.")
        else:
            show_df(sugg, hide_index=True)
            if st.button("Apply all suggestions (invalid values become missing)"):
                new, msgs = clean, []
                for row in sugg.itertuples():
                    try:
                        new, m = convert_dtype(new, row.Column, row.Suggested, strict=False)
                        msgs.append(m)
                    except Exception as err:
                        msgs.append(f"'{row.Column}': {err}")
                apply_clean(new, " ".join(msgs))
        st.subheader("Manual conversion")
        col = st.selectbox("Column", list(clean.columns), key="dt_col")
        target = st.selectbox("Convert to", ["Integer", "Float", "String (text)", "Category",
                                             "Datetime", "Boolean"], key="dt_target")
        strict = st.checkbox("Cancel if any value cannot be converted", key="dt_strict")
        allow_loss = st.checkbox("Allow conversion even if more than 50% of values become missing",
                                 key="dt_allow_loss")
        st.caption(f"Current type of '{col}': {clean[col].dtype}")
        if st.button("Convert column"):
            try:
                new, msg = convert_dtype(clean, col, target, strict, allow_loss)
                apply_clean(new, msg)
            except Exception as err:
                st.error(f"Conversion failed: {err}")

    with tabs[3]:
        if not numeric:
            st.info("No numerical columns available for outlier detection.")
        else:
            k = st.slider("IQR multiplier", 1.0, 3.0, 1.5, 0.1, key="out_k")
            table = outlier_table(clean, numeric, k)
            show_df(table, hide_index=True)
            with_out = table[table["Outliers"] > 0]["Column"].tolist() if not table.empty else []
            if not with_out:
                st.success("No outliers detected with this multiplier.")
            else:
                cols = st.multiselect("Columns to handle", with_out, default=with_out, key="out_cols")
                action = st.selectbox("Action", ["Cap (winsorize)", "Remove rows",
                                                 "Replace with median", "Replace with NaN"], key="out_act")
                if st.button("Apply outlier handling"):
                    if not cols:
                        st.warning("Select at least one column.")
                    else:
                        new, msg = handle_outliers(clean, cols, k, action)
                        apply_clean(new, msg)

    with tabs[4]:
        st.subheader("Standardize text columns")
        text_cols = [c for c in categorical if is_text_dtype(clean[c])]
        if not text_cols:
            st.info("No text columns found.")
        else:
            cols = st.multiselect("Text columns", text_cols, key="tx_cols")
            case = st.selectbox("Letter case", ["Keep as is", "Title Case", "lowercase", "UPPERCASE"], key="tx_case")
            ph = st.checkbox("Treat placeholders (Missing, Unknown, N/A, null, ...) as missing values", True, key="tx_ph")
            if st.button("Standardize text"):
                if cols:
                    new, msg = standardize_text(clean, cols, case, ph)
                    apply_clean(new, msg)
                else:
                    st.warning("Select at least one column.")
            st.subheader("Extract numbers from text")
            st.caption("Removes stray characters (e.g. '85%') and converts to numbers; "
                       "unreadable values become missing.")
            ncols = st.multiselect("Columns", text_cols, key="nx_cols")
            if st.button("Convert text to numbers"):
                if ncols:
                    new, msg = numbers_from_text(clean, ncols)
                    apply_clean(new, msg)
                else:
                    st.warning("Select at least one column.")

    if st.session_state.clean_log:
        with st.expander("Cleaning log", expanded=False):
            for x in st.session_state.clean_log:
                st.write("• " + x)

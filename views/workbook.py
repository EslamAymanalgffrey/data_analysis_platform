"""Overview and preview of all worksheets in the uploaded Excel file."""
import pandas as pd
import streamlit as st

from .ui import show_df


def show_workbook(info, active_sheet):
    st.caption(f"Analysis, cleaning, charts and exports use only the sheet **{active_sheet}**. "
               "Previews here are read-only (first 100 rows).")
    show_df(pd.DataFrame([{
        "Worksheet": name, "Rows": v["rows"], "Columns": v["cols"],
        "Status": "Unreadable" if v["error"] else "Empty" if not v["rows"] else "OK",
        "Selected for analysis": name == active_sheet,
    } for name, v in info.items()]), hide_index=True)
    name = st.selectbox("Preview worksheet", list(info), key="wb_preview")
    sheet = info[name]
    if sheet["error"]:
        st.error(f"This sheet could not be read: {sheet['error']}")
    elif sheet["preview"].empty:
        st.info("This sheet has no data rows.")
    else:
        show_df(sheet["preview"], hide_index=True)

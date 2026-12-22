"""Automated Data Analysis & Visualization Platform.

Run with:  streamlit run app.py
Entry point only: page configuration, upload, navigation. Logic lives in modules/,
page layouts in views/.
"""
import streamlit as st

from modules import session_manager as session
from modules.data_loader import (default_sheet, file_fingerprint, is_excel, read_dataset,
                                 read_workbook_info)
from modules.helpers import PAGES
from views.cleaning import page_cleaning
from views.dashboard import page_dashboard
from views.eda import page_eda
from views.explorer import page_explorer
from views.export import page_export
from views.preprocessing import page_preprocessing
from views.visualization import page_visualization
from views.workbook import show_workbook

st.set_page_config(page_title="Data Analysis Platform", page_icon="📊", layout="wide")

PAGE_FUNCTIONS = dict(zip(PAGES, [page_dashboard, page_explorer, page_cleaning, page_eda,
                                  page_visualization, page_preprocessing, page_export]))


@st.cache_data(show_spinner="Reading workbook...", max_entries=3)
def cached_workbook_info(fingerprint, _data):
    """Cached by content hash, so reruns do not re-read the workbook."""
    return read_workbook_info(_data)


def load_upload(uploaded):
    """Load the upload only when its content or selected worksheet changed."""
    data = uploaded.getvalue()
    fingerprint = file_fingerprint(data)
    sheet, workbook = None, None
    if is_excel(uploaded.name):
        try:
            workbook = cached_workbook_info(fingerprint, data)
        except Exception as err:
            session.clear_dataset()
            st.sidebar.error(f"Could not read the Excel file: {err}")
            return
        names = list(workbook)
        sheet = st.sidebar.selectbox(
            "Worksheet", names, index=default_sheet(workbook), key="sheet",
            format_func=lambda n: f"{n} ({workbook[n]['rows']:,} x {workbook[n]['cols']})")
    signature = (fingerprint, sheet)
    if signature == st.session_state.sig:
        return
    try:
        df = read_dataset(data, uploaded.name, sheet)
    except Exception as err:
        if st.session_state.orig is not None:
            session.clear_dataset()  # never keep showing results of a previous dataset
        st.sidebar.error(f"Could not load the data: {err}")
        if workbook:
            st.session_state.workbook = workbook
        return
    session.load_new_dataset(df, signature, uploaded.name, sheet, workbook)
    st.sidebar.success(f"Loaded {df.shape[0]:,} rows x {df.shape[1]} columns")


def sidebar():
    """Upload widget, worksheet selector, navigation and data-source choice."""
    st.sidebar.title("📊 Data Analysis Platform")
    uploaded = st.sidebar.file_uploader("Upload a dataset", type=["csv", "xlsx", "xls"], key="upload")
    if uploaded is not None:
        load_upload(uploaded)
    elif st.session_state.sig is not None or st.session_state.workbook:
        session.clear_dataset()

    if st.session_state.orig is None:
        return
    st.sidebar.divider()
    st.sidebar.radio("Navigation", PAGES, key="page")
    sources = ["Cleaned", "Original"] + (["Preprocessed"] if st.session_state.processed is not None else [])
    if st.session_state.get("source") not in sources:
        st.session_state.source = "Cleaned"
    st.sidebar.radio("Data used for Explorer / EDA / Charts", sources, key="source")


def main():
    session.init_state()
    sidebar()
    if st.session_state.orig is None:
        st.title("📊 Automated Data Analysis & Visualization Platform")
        st.info("👈 Upload a CSV or Excel file in the sidebar to begin.")
        st.markdown(
            "**What you can do**\n"
            "- Explore any dataset (types, statistics, filters)\n"
            "- Clean it (missing values, duplicates, types, IQR outliers)\n"
            "- Run EDA (statistics, GroupBy, correlation) and build 7 chart types\n"
            "- Preprocess (label / one-hot encoding, scaling)\n"
            "- Export cleaned data, reports (Markdown / PDF) and charts"
        )
        if st.session_state.workbook:  # selected sheet failed: let the user inspect the others
            show_workbook(st.session_state.workbook, st.session_state.get("sheet"))
        return
    PAGE_FUNCTIONS[st.session_state.get("page", "Dashboard")]()


main()

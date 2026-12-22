"""Export & Download page. Every generated file is tied to the current data version."""
import pandas as pd
import streamlit as st

from modules.data_validation import column_summary
from modules.export_manager import (df_to_csv_bytes, df_to_excel_bytes, fig_to_html_bytes,
                                    figures_to_zip, png_export_status, safe_filename)
from modules.report_generator import build_markdown_report, build_pdf_report
from modules.session_manager import clear_figures, get_artifact, set_artifact, show_flash


def page_export():
    st.header("📦 Export & Download")
    show_flash()
    ss = st.session_state
    clean, proc = ss.clean, ss.processed
    st.caption(f"Source: {ss.file_name}" + (f" / sheet {ss.sheet_name}" if ss.sheet_name else "")
               + f" · data version {ss.data_version}")

    with st.spinner("Checking PNG export support..."):
        status = png_export_status()
    if status == "ready":
        st.success("🟢 PNG export enabled: saved charts are embedded as images in the PDF and ZIP.")
    elif status == "missing":
        st.warning("🟡 HTML-only: 'kaleido' is not installed, so the PDF and ZIP contain no PNG images "
                   "(pip install kaleido, then restart the app).")
    else:
        st.warning("🟠 HTML-only: 'kaleido' is installed but could not render a test chart. Kaleido 1.x "
                   "needs Google Chrome (run plotly_get_chrome, then restart the app).")

    st.subheader("1. Datasets")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"**Cleaned dataset** ({clean.shape[0]:,} x {clean.shape[1]})")
        st.download_button("⬇ Cleaned data (CSV)", df_to_csv_bytes(clean), "cleaned_data.csv", "text/csv")
        if clean.shape[0] >= 1_048_576:
            st.warning("The dataset is too large for an Excel sheet (limit 1,048,576 rows). Use CSV.")
        elif st.button("Prepare Excel file (cleaned data)"):
            sheets = {"Cleaned Data": clean, "Column Summary": column_summary(clean),
                      "Cleaning Log": pd.DataFrame({"Operation": ss.clean_log or ["None"]})}
            if proc is not None and proc.shape[0] < 1_048_576:
                sheets["Preprocessed Data"] = proc
            try:
                set_artifact("excel", df_to_excel_bytes(sheets))
            except ValueError as err:
                st.error(f"Could not build the Excel file: {err}")
        if get_artifact("excel"):
            st.download_button("⬇ Cleaned data (Excel)", get_artifact("excel"), "cleaned_data.xlsx",
                               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    with c2:
        if proc is not None:
            st.markdown(f"**Preprocessed dataset** ({proc.shape[0]:,} x {proc.shape[1]})")
            st.download_button("⬇ Preprocessed data (CSV)", df_to_csv_bytes(proc), "preprocessed_data.csv", "text/csv")
        else:
            st.info("No preprocessed dataset yet (see Data Preprocessing).")

    st.subheader("2. Analysis report")
    st.caption("The report uses the current cleaned data, your logs, saved GroupBy/Correlation tables "
               "and saved charts. Regenerate it after making changes.")
    if st.button("Generate report"):
        args = (ss.orig, clean, proc, ss.clean_log, ss.prep_log, ss.extra_tables)
        name = ss.file_name + (f" (sheet: {ss.sheet_name})" if ss.sheet_name else "")
        for key, builder in (("report_md", build_markdown_report), ("report_pdf", build_pdf_report)):
            try:
                with st.spinner("Building report..."):
                    result = builder(*args, dataset_name=name, figs=ss.figs)
                set_artifact(key, result.encode("utf-8") if isinstance(result, str) else result)
            except Exception as err:
                st.error(f"Could not build the report: {err}")
    r1, r2 = st.columns(2)
    if get_artifact("report_md"):
        r1.download_button("⬇ Report (Markdown)", get_artifact("report_md"), "analysis_report.md", "text/markdown")
    if get_artifact("report_pdf"):
        r2.download_button("⬇ Report (PDF)", get_artifact("report_pdf"), "analysis_report.pdf", "application/pdf")

    st.subheader("3. Visualizations")
    if not ss.figs:
        st.info("No charts saved yet. In the Visualization page, press **Save chart to report**.")
    else:
        for i, (title, item) in enumerate(ss.figs.items()):
            a, b = st.columns([4, 1])
            a.write(f"📈 {title} [{item['source']} data]")
            b.download_button("HTML", fig_to_html_bytes(item["fig"]), f"{safe_filename(title)}.html",
                              "text/html", key=f"dl_{i}")
        if st.button("Prepare ZIP of all charts"):
            data, has_png = figures_to_zip(ss.figs)
            set_artifact("zip", data)
            if not has_png:
                st.info("ZIP contains HTML charts only (see the PNG export status at the top of this page).")
        if get_artifact("zip"):
            st.download_button("⬇ All charts (ZIP)", get_artifact("zip"), "charts.zip", "application/zip")
        if st.button("Clear saved charts"):
            clear_figures()
            st.rerun()

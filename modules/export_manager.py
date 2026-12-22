"""CSV, Excel and chart exports."""
import importlib.util
import io
import re
import zipfile
from functools import lru_cache

import pandas as pd
import plotly.express as px
import plotly.io as pio
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE

from .helpers import is_text_dtype, unique_names

EXCEL_MAX_ROWS, EXCEL_MAX_COLS = 1_048_575, 16_384


def df_to_csv_bytes(df):
    """UTF-8 with BOM so that Excel shows Arabic text correctly."""
    return df.to_csv(index=False).encode("utf-8-sig")


def _excel_safe(frame):
    """Remove characters Excel cannot store."""
    out = frame.copy()
    clean = lambda v: ILLEGAL_CHARACTERS_RE.sub("", v) if isinstance(v, str) else v
    out.columns = unique_names([clean(str(c)) for c in out.columns])
    for c in out.columns:
        if is_text_dtype(out[c]) or isinstance(out[c].dtype, pd.CategoricalDtype):
            out[c] = out[c].astype(object).map(clean)
    return out


def df_to_excel_bytes(sheets):
    """Write {sheet_name: dataframe} to an in-memory .xlsx file."""
    for name, frame in sheets.items():
        if len(frame) > EXCEL_MAX_ROWS or frame.shape[1] > EXCEL_MAX_COLS:
            raise ValueError(f"'{name}' is too large for Excel. Use CSV instead.")
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            _excel_safe(frame).to_excel(writer, sheet_name=name[:31], index=False)
            for row in writer.sheets[name[:31]].iter_rows():
                for cell in row:
                    if cell.data_type == "f":  # data starting with '=' must stay text
                        cell.data_type = "s"
    return buffer.getvalue()


def safe_filename(title):
    return re.sub(r"[^\w\-]+", "_", title).strip("_")[:40] or "chart"


def export_ready(fig):
    """Copy of a figure with real colours.

    Streamlit's chart theme stores placeholder colours (#000001, #000002, ...) that
    only its browser component replaces, so exported charts would look black.
    """
    palette = px.colors.qualitative.Plotly
    text = re.sub(r"#0000([0-4]\d)\b",
                  lambda m: palette[(int(m[1]) - 1) % len(palette)] if int(m[1]) else m[0], fig.to_json())
    return pio.from_json(text, skip_invalid=True)


def fig_to_html_bytes(fig):
    return export_ready(fig).to_html(include_plotlyjs="cdn").encode("utf-8")


def fig_to_png_bytes(fig):
    """Render a figure as PNG. Returns None if kaleido/Chrome is unavailable."""
    if importlib.util.find_spec("kaleido") is None:
        return None
    try:
        return export_ready(fig).to_image(format="png", width=1000, height=560, scale=1)
    except Exception:  # rendering is optional; the UI reports the missing PNG
        return None


@lru_cache(maxsize=1)
def png_export_status():
    """'ready', 'missing' (no kaleido) or 'failed' (installed but cannot render)."""
    if importlib.util.find_spec("kaleido") is None:
        return "missing"
    return "ready" if fig_to_png_bytes(px.scatter(x=[0, 1], y=[0, 1])) else "failed"


def figures_to_zip(figs):
    """ZIP of all charts as HTML (plus PNG when possible). Returns (bytes, has_png)."""
    buffer, has_png = io.BytesIO(), False
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for i, (title, item) in enumerate(figs.items(), 1):
            name = f"{i:02d}_{safe_filename(title)}"
            archive.writestr(f"{name}.html", fig_to_html_bytes(item["fig"]))
            png = fig_to_png_bytes(item["fig"])
            if png:
                has_png = True
                archive.writestr(f"{name}.png", png)
    return buffer.getvalue(), has_png

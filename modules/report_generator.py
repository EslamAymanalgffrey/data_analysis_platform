"""Markdown and PDF analysis reports."""
import io
import pathlib
import re
from datetime import datetime
from xml.sax.saxutils import escape

import arabic_reshaper
import numpy as np
import pandas as pd
from bidi.algorithm import get_display
from reportlab.lib import colors
from reportlab.lib.enums import TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from .data_quality import quality_report
from .data_validation import column_summary, missing_table, split_columns
from .eda import categorical_stats, frequency_table, numeric_stats, top_correlations
from .export_manager import fig_to_png_bytes

TITLE = "Automated Data Analysis & Visualization Platform"
ASSETS = pathlib.Path(__file__).resolve().parent.parent / "assets"
FONT, BOLD = "DejaVu", "DejaVu-Bold"
ARABIC = re.compile(r"[\u0600-\u06ff\u0750-\u077f]")
PAGE_WIDTH = A4[0] - 3 * cm
MAX_CELL_CHARS = 120
MAX_REPORT_COLUMNS = 100  # keeps reports of very wide datasets readable


def build_sections(orig, clean, processed, clean_log, prep_log, extra_tables,
                   dataset_name="dataset"):
    """Report content as [(heading, [text or DataFrame, ...])], shared by both formats."""
    q = quality_report(clean)
    numeric, categorical, dts = split_columns(clean)
    overview = [
        f"Dataset: {dataset_name}",
        f"Original: {orig.shape[0]:,} rows x {orig.shape[1]} columns",
        f"Cleaned: {clean.shape[0]:,} rows x {clean.shape[1]} columns",
        f"Numerical: {len(numeric)}, categorical: {len(categorical)}, datetime: {len(dts)}",
    ]
    if clean.shape[1] > MAX_REPORT_COLUMNS:
        overview.append(f"Per-column tables show the first {MAX_REPORT_COLUMNS} columns only.")
    shown = clean.iloc[:, :MAX_REPORT_COLUMNS]
    numeric_shown = [c for c in numeric if c in shown.columns]
    categorical_shown = [c for c in categorical if c in shown.columns]

    missing = missing_table(clean)
    missing = missing[missing["Missing"] > 0]
    sections = [
        ("Dataset Overview", overview),
        ("Data Quality (cleaned data)",
         [f"Quality score: {q['score']}/100", f"Missing cells: {q['missing']:,} ({q['missing_pct']:.2f}%)",
          f"IQR outliers: {q['outliers']:,}"] + [f"Issue: {i}" for i in q["issues"]]),
        ("Missing-Value Analysis",
         [f"Original data had {int(orig.isna().sum().sum()):,} missing cells.",
          missing if len(missing) else "No missing values in the cleaned data."]),
        ("Duplicate Rows", [f"Original data: {int(orig.duplicated().sum()):,}. "
                            f"Cleaned data: {q['duplicates']:,}."]),
        ("Column Information", [column_summary(shown)]),
    ]
    if numeric_shown:
        sections.append(("Descriptive Statistics (numerical)", [numeric_stats(clean, numeric_shown)]))
    if categorical_shown:
        sections.append(("Categorical Summary", [categorical_stats(clean, categorical_shown)]))
        for col in [c for c in categorical_shown if 1 < clean[c].nunique() <= 30][:3]:
            sections.append((f"Frequency Distribution: {col}", [frequency_table(clean[col]).head(10)]))
    if len(numeric_shown) >= 2:
        top = top_correlations(clean[numeric_shown].corr(), 10)
        if not top.empty:
            sections.append(("Strongest Correlations (Pearson)", [top]))
    for title, item in extra_tables.items():
        table = item["table"]
        note = [f"First 40 of {len(table):,} rows."] if len(table) > 40 else []
        sections.append((f"Saved analysis: {title}", note + [table.head(40)]))
    sections.append(("Cleaning Operations", clean_log or ["None applied."]))
    prep = list(prep_log) or ["None applied."]
    if processed is not None:
        prep.append(f"Preprocessed dataset: {processed.shape[0]:,} rows x {processed.shape[1]} columns")
    sections.append(("Preprocessing Operations", prep))
    return sections


def _fmt(value):
    if isinstance(value, (float, np.floating)):
        if pd.isna(value):
            return ""
        if value and abs(value) < 0.001:
            return f"{value:.3g}"
        return f"{value:,.4f}".rstrip("0").rstrip(".")
    return "" if value is None or value is pd.NA else str(value)


def build_markdown_report(*args, figs=None, **kwargs):
    lines = [f"# {TITLE}", "## Data Analysis Report", f"Generated: {datetime.now():%Y-%m-%d %H:%M}"]
    for heading, items in build_sections(*args, **kwargs):
        lines += ["", f"## {heading}"]
        for item in items:
            if isinstance(item, pd.DataFrame):
                safe = item.map(lambda v: _fmt(v).replace("|", "\\|").replace("\n", " "))
                safe.columns = [str(c).replace("|", "\\|") for c in item.columns]
                lines += ["", safe.to_markdown(index=False, disable_numparse=True), ""]
            else:
                lines.append(f"- {item}")
    lines += ["", "## Saved Visualizations"] + ([f"- {t}" for t in figs or {}] or ["- None saved."])
    return "\n".join(lines)


def _register_fonts():
    if FONT not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont(FONT, str(ASSETS / "DejaVuSans.ttf")))
        pdfmetrics.registerFont(TTFont(BOLD, str(ASSETS / "DejaVuSans-Bold.ttf")))
        pdfmetrics.registerFontFamily(FONT, normal=FONT, bold=BOLD, italic=FONT, boldItalic=BOLD)


def _paragraph(text, style, width):
    """Paragraph with Arabic shaping and right-to-left ordering.

    Arabic is wrapped into lines BEFORE reordering, otherwise the lines of a long
    sentence would be printed in the wrong order.
    """
    text = str(text)
    if not ARABIC.search(text):
        return Paragraph(escape(text), style)
    shaped = arabic_reshaper.reshape(text)
    lines = []
    for part in shaped.splitlines():
        lines += simpleSplit(part, style.fontName, style.fontSize, max(width - 4, 20))
    rtl = ParagraphStyle(style.name + "_rtl", parent=style, alignment=TA_RIGHT)
    return Paragraph("<br/>".join(escape(get_display(line)) for line in lines), rtl)


def _tables(frame, styles):
    """Split wide tables into page-width blocks that repeat the first column."""
    per_block = 7
    others = list(range(1, frame.shape[1]))
    blocks = [[0] + others[i:i + per_block - 1] for i in range(0, len(others), per_block - 1)] or [[0]]
    for block in blocks:
        part = frame.iloc[:, block]
        first = min(4.2 * cm, PAGE_WIDTH / len(block) * 1.6) if len(block) > 1 else PAGE_WIDTH
        rest = (PAGE_WIDTH - first) / max(len(block) - 1, 1)
        widths = [first] + [rest] * (len(block) - 1)
        cell = lambda v, s, w: _paragraph(v[:MAX_CELL_CHARS], s, w - 8)
        data = [[cell(str(c), styles["head"], w) for c, w in zip(part.columns, widths)]]
        data += [[cell(_fmt(v), styles["cell"], w) for v, w in zip(row, widths)]
                 for row in part.itertuples(index=False, name=None)]
        table = Table(data, colWidths=widths, repeatRows=1)
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dfe7f5")),
            ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ]))
        yield table
        yield Spacer(1, 5)


def _footer(canvas, doc):
    canvas.setFont(FONT, 8)
    canvas.drawCentredString(A4[0] / 2, 0.8 * cm, f"Page {doc.page}")


def build_pdf_report(orig, clean, processed, clean_log, prep_log, extra_tables,
                     dataset_name="dataset", figs=None):
    _register_fonts()
    base = getSampleStyleSheet()
    styles = {
        "title": ParagraphStyle("t", parent=base["Title"], fontName=BOLD, fontSize=15, leading=20),
        "h": ParagraphStyle("h", parent=base["Heading2"], fontName=BOLD, fontSize=12),
        "body": ParagraphStyle("b", parent=base["BodyText"], fontName=FONT, fontSize=9, leading=13),
        "cell": ParagraphStyle("c", fontName=FONT, fontSize=7, leading=9),
        "head": ParagraphStyle("ch", fontName=BOLD, fontSize=7, leading=9),
    }
    add = lambda text, style="body": story.append(_paragraph(text, styles[style], PAGE_WIDTH))
    story = []
    add(TITLE, "title")
    add(f"Data Analysis Report - generated {datetime.now():%Y-%m-%d %H:%M}")
    for heading, items in build_sections(orig, clean, processed, clean_log, prep_log,
                                         extra_tables, dataset_name):
        add(heading, "h")
        for item in items:
            if isinstance(item, pd.DataFrame):
                story.extend(_tables(item, styles))
            else:
                add(item)
    add("Visualizations", "h")
    if not figs:
        add("No charts were saved.")
    for title, entry in (figs or {}).items():
        label = _paragraph(f"{title} [{entry['source']} data]", styles["body"], PAGE_WIDTH)
        png = fig_to_png_bytes(entry["fig"])
        if png:
            chart = Image(io.BytesIO(png), width=PAGE_WIDTH, height=PAGE_WIDTH * 0.56)
        else:
            chart = _paragraph("(Image not embedded: PNG export needs kaleido and Chrome/Chromium.)",
                               styles["body"], PAGE_WIDTH)
        story.append(KeepTogether([label, chart]))  # title and chart stay on one page
    buffer = io.BytesIO()
    SimpleDocTemplate(buffer, pagesize=A4, leftMargin=1.5 * cm, rightMargin=1.5 * cm,
                      topMargin=1.5 * cm, bottomMargin=1.5 * cm, title="Data Analysis Report"
                      ).build(story, onFirstPage=_footer, onLaterPages=_footer)
    return buffer.getvalue()

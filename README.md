# Automated Data Analysis & Visualization Platform

Streamlit app that cleans, explores, visualizes, preprocesses and exports any CSV/Excel dataset.

## Structure
| Path | Responsibility |
|---|---|
| `app.py` | Page config, upload, worksheet selection, navigation |
| `modules/data_loader.py` | CSV/Excel reading, encodings, delimiters, SHA-256 identity, worksheets |
| `modules/data_validation.py` | Type detection, normalisation, validation, column summary |
| `modules/data_cleaning.py` | Missing values, duplicates, conversion, IQR handling, text |
| `modules/data_quality.py` | IQR fences and quality report |
| `modules/eda.py` | Statistics, frequencies, GroupBy, correlation |
| `modules/visualization.py` | The seven chart builders |
| `modules/preprocessing.py` | Label/One-Hot encoding, StandardScaler, MinMaxScaler |
| `modules/report_generator.py` | Markdown and PDF reports |
| `modules/export_manager.py` | CSV, Excel, chart HTML/PNG/ZIP |
| `modules/session_manager.py` | Session state, data version, invalidation |
| `modules/helpers.py` | Constants and small helpers |
| `views/` | One file per application section (UI only), plus the workbook preview |
| `assets/` | DejaVu fonts (Arabic-capable) for the PDF |
| `tests/` | Automated tests |

`views/` is deliberately not called `pages/`, which Streamlit treats as automatic multipage.

## State rule
All data changes go through `session_manager`. Each change increases `data_version` and discards
reports, Excel/ZIP/PNG files, and saved charts/tables built from the changed data.

## Run locally
    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    streamlit run app.py

PNG export (charts inside the PDF) needs Chrome or Chromium installed.
`packages.txt` requests Chromium on Streamlit Community Cloud.

## Tests
    pip install -r requirements-dev.txt
    python -m pytest tests -q

## Limitations
- PDF fonts cover Latin and Arabic; CJK text and emoji will not render.
- Per-column report tables are limited to the first 100 columns.
- Text dates are auto-detected only in ISO form (2024-01-31); use Data Cleaning for other formats.

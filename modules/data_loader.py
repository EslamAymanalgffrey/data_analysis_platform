"""CSV / Excel reading, worksheet detection and content-based dataset identity."""
import csv
import hashlib
import io

import pandas as pd

from .data_validation import normalize_frame, validate_frame

EXCEL_EXTENSIONS = (".xlsx", ".xls")


def file_fingerprint(data):
    """SHA-256 of the uploaded bytes."""
    return hashlib.sha256(data).hexdigest()


def is_excel(filename):
    return filename.lower().endswith(EXCEL_EXTENSIONS)


def decode_text(data):
    """Decode CSV bytes: UTF-8/16 first, then Arabic Windows-1256 or Latin-1."""
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return data.decode("utf-16")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        pass
    try:
        text = data.decode("cp1256")
        high = [ch for ch in text if ord(ch) > 127]
        arabic = sum("\u0600" <= ch <= "\u06ff" for ch in high)
        if high and arabic / len(high) > 0.7:
            # Latin text also maps to Arabic letters, so require Arabic words (3+ in a row).
            run = longest = 0
            for ch in text:
                run = run + 1 if "\u0621" <= ch <= "\u064a" else 0
                longest = max(longest, run)
            if longest >= 3:
                return text
    except UnicodeDecodeError:
        pass
    return data.decode("latin-1")


def detect_delimiter(text):
    """Guess the delimiter from the header line; a single column keeps ','."""
    header = next((line for line in text.splitlines() if line.strip()), "")
    try:
        row_counts = {d: len(next(csv.reader([header], delimiter=d))) for d in ",;\t|"}
    except csv.Error:
        return ","
    best = max(row_counts, key=row_counts.get)
    return best if row_counts[best] > 1 else ","


def read_dataset(data, filename, sheet=None):
    """Read CSV or Excel bytes into a validated dataframe (ValueError on problems)."""
    if is_excel(filename):
        df = pd.read_excel(io.BytesIO(data), sheet_name=sheet if sheet is not None else 0)
    elif filename.lower().endswith(".csv"):
        text = decode_text(data)
        if not text.strip():
            raise ValueError("The file is empty.")
        df = pd.read_csv(io.StringIO(text), sep=detect_delimiter(text))
    else:
        raise ValueError("Unsupported file type. Please upload CSV, XLSX or XLS.")
    validate_frame(df)
    return normalize_frame(df)


def read_workbook_info(data):
    """Every worksheet with its size and a preview, in workbook order."""
    info = {}
    with pd.ExcelFile(io.BytesIO(data)) as book:
        for name in book.sheet_names:
            try:
                df = book.parse(name)
                info[name] = {"rows": len(df), "cols": df.shape[1], "preview": df.head(100),
                              "error": None}
            except Exception as err:  # one broken sheet must not hide the others
                info[name] = {"rows": 0, "cols": 0, "preview": pd.DataFrame(), "error": str(err)}
    return info


def default_sheet(info):
    """Index of the sheet with the most cells (the likely main data sheet)."""
    sizes = [v["rows"] * v["cols"] for v in info.values()]
    return sizes.index(max(sizes)) if sizes else 0

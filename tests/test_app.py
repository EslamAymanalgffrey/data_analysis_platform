"""Run with:  python -m pytest tests -q"""
import io
import pathlib

import numpy as np
import pandas as pd
import pytest
from pypdf import PdfReader
from streamlit.testing.v1 import AppTest

from modules import visualization as viz
from modules.data_cleaning import handle_missing, handle_outliers, remove_duplicates
from modules.data_loader import default_sheet, read_dataset, read_workbook_info
from modules.eda import frequency_table
from modules.export_manager import df_to_csv_bytes, df_to_excel_bytes, export_ready, figures_to_zip
from modules.helpers import PAGES
from modules.preprocessing import label_encode, one_hot_encode, scale_columns
from modules.report_generator import build_markdown_report, build_pdf_report

APP = str(pathlib.Path(__file__).resolve().parent.parent / "app.py")
XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def csv(df):
    return df.to_csv(index=False).encode()


def workbook(sheets):
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer) as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name, index=False)
    return buffer.getvalue()


def sample():
    """An 'unseen' dataset: numbers, text, bool, dates, missing, duplicates, constant, high-cardinality."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "count": rng.integers(1, 50, 80), "Value": rng.normal(100, 15, 80),
        "المدينة": rng.choice(["القاهرة", "الإسكندرية", "طنطا"], 80),
        "active": rng.choice([True, False], 80),
        "joined": pd.date_range("2024-01-01", periods=80).astype(str),
        "constant": 1, "code": [f"u{i}" for i in range(80)],
    })
    df.loc[[3, 7], "Value"] = np.nan
    df.loc[5, "Value"] = 10_000
    return pd.concat([df, df.iloc[:4]], ignore_index=True)


def run_app(name, data, mime="text/csv"):
    at = AppTest.from_file(APP, default_timeout=90).run()
    return upload(at, name, data, mime)


def upload(at, name, data, mime="text/csv"):
    at.file_uploader[0].upload(name, data, mime).run()
    assert not at.exception, at.exception
    return at


def goto(at, page):
    at.sidebar.radio(key="page").set_value(page).run()
    assert not at.exception, (page, at.exception)
    return at


def click(at, label):
    next(b for b in at.button if b.label == label).click().run()
    assert not at.exception, at.exception
    return at


DATASETS = {
    "mixed": sample(),
    "only_numeric": pd.DataFrame({"a": range(30), "b": np.arange(30) ** 2}),
    "only_text": pd.DataFrame({"a": list("abcab") * 3, "b": list("xyzzy") * 3}),
    "one_row": pd.DataFrame({"a": [1], "b": ["x"]}),
    "two_rows_one_column": pd.DataFrame({"z": [5, 5]}),
    "mostly_missing": pd.DataFrame({"a": [np.nan] * 5 + [1.0], "b": [None] * 6}),
    "wide": pd.DataFrame(np.ones((5, 130)), columns=[f"a very long column name number {i}" for i in range(130)]),
}


@pytest.mark.parametrize("name", DATASETS)
def test_every_page_renders_for_any_dataset(name):
    at = run_app(f"{name}.csv", csv(DATASETS[name]))
    for page in PAGES:
        goto(at, page)
    goto(at, "Data Preprocessing")
    click(at, "▶ Start / restart from cleaned data")
    goto(at, "Export & Download")
    click(at, "Generate report")
    assert set(at.session_state["artifacts"]) == {"report_md", "report_pdf"}, [e.value for e in at.error]


@pytest.mark.parametrize("data", [b"", b"a,b\n", b"a,b\n,\n"])
def test_empty_files_are_rejected_politely(data):
    at = run_app("empty.csv", data)
    assert at.sidebar.error and at.session_state["orig"] is None


def test_all_chart_types_in_app():
    at = goto(run_app("s.csv", csv(sample())), "Visualization")
    for kind in viz.CHART_TYPES:
        at.selectbox(key="viz_kind").set_value(kind).run()
        assert not at.exception and not at.error, (kind, [e.value for e in at.error])
        click(at, "💾 Save chart to report")
    assert len(at.session_state["figs"]) == 7
    for item in at.session_state["figs"].values():  # no placeholder (black) colours in exports
        assert "#000001" not in export_ready(item["fig"]).to_json()


def test_cleaning_invalidates_generated_outputs():
    at = goto(run_app("s.csv", csv(sample())), "Visualization")
    click(at, "💾 Save chart to report")
    goto(at, "Export & Download")
    click(at, "Generate report")
    click(at, "Prepare Excel file (cleaned data)")
    click(at, "Prepare ZIP of all charts")
    assert set(at.session_state["artifacts"]) == {"report_md", "report_pdf", "excel", "zip"}
    version = at.session_state["data_version"]
    goto(at, "Data Cleaning")
    click(at, "Remove duplicate rows")
    assert at.session_state["data_version"] > version
    assert not at.session_state["artifacts"] and not at.session_state["figs"]
    assert len(at.session_state["clean"]) == 80
    click(at, "⟲ Undo last step")
    assert len(at.session_state["clean"]) == 84


def test_same_name_and_size_but_different_content():
    first, second = b"a,b\n1,2\n3,4\n", b"a,b\n9,8\n7,6\n"
    assert len(first) == len(second)
    at = run_app("data.csv", first)
    goto(at, "Export & Download")
    click(at, "Generate report")
    version = at.session_state["data_version"]
    at.run()
    assert at.session_state["data_version"] == version  # rerun does not reload
    upload(at, "data.csv", second)
    assert at.session_state["orig"]["a"].tolist() == [9, 7]
    assert not at.session_state["artifacts"]


def test_switching_dataset_with_widgets_selected():
    at = goto(run_app("s.csv", csv(sample())), "Exploratory Data Analysis")
    upload(at, "other.csv", csv(DATASETS["only_text"]))
    for page in PAGES:
        goto(at, page)


def test_excel_worksheets():
    sheets = {"About": pd.DataFrame({"note": ["x"]}), "Numbers": sample(), "Empty": pd.DataFrame()}
    data = workbook(sheets)
    info = read_workbook_info(data)
    assert list(info) == list(sheets) and default_sheet(info) == 1
    at = run_app("book.xlsx", data, XLSX)
    assert at.session_state["sheet_name"] == "Numbers"
    at.sidebar.selectbox(key="sheet").set_value("About").run()
    assert at.session_state["clean"].columns.tolist() == ["note"]
    at.sidebar.selectbox(key="sheet").set_value("Empty").run()
    assert not at.exception and at.sidebar.error and at.session_state["orig"] is None
    at.sidebar.selectbox(key="sheet").set_value("Numbers").run()
    goto(at, "Data Explorer")
    assert at.session_state["clean"].shape == (84, 7)
    upload(at, "single.xlsx", workbook({"S": sample()}), XLSX)
    assert at.session_state["sheet_name"] == "S"


def test_frequency_order_and_cumulative():
    s = pd.Series([1, 2, 3, 11, 12, 21, 22, 23, 24, 25, np.nan])
    binned = frequency_table(s, bins=3)
    assert binned["Frequency"].tolist() == [3, 2, 5]
    assert binned["Cumulative Frequency"].tolist() == [3, 5, 10]
    assert binned["Cumulative %"].tolist() == [30.0, 50.0, 100.0]
    assert frequency_table(pd.Series([10, 2, 2, 1]))["Value"].tolist() == ["1.0", "2.0", "10.0"]
    assert frequency_table(pd.Series(list("abbccc")))["Value"].tolist() == ["c", "b", "a"]
    assert frequency_table(pd.Series([np.nan, np.inf])).empty


def test_cleaning_functions():
    df = read_dataset(csv(sample()), "s.csv")
    for strategy in ["Mean", "Median", "Mode", "Drop Missing Values"]:
        assert handle_missing(df, ["Value"], strategy)[0]["Value"].isna().sum() == 0
    assert len(remove_duplicates(df)[0]) == 80
    for action in ["Cap (winsorize)", "Remove rows", "Replace with median", "Replace with NaN"]:
        assert 10_000 not in handle_outliers(df, ["Value", "count"], 1.5, action)[0]["Value"].values
    nullable = pd.DataFrame({"n": pd.array([1, 2, 3, 4, 5, 6, 1000], dtype="Int64")})
    assert handle_outliers(nullable, ["n"], 1.5, "Replace with median")[0]["n"].max() == 6


def test_preprocessing():
    df = handle_missing(read_dataset(csv(sample()), "s.csv"), ["Value"], "Median")[0]
    assert "active_label" in label_encode(df, ["active"], False)[0]
    assert any(c.startswith("المدينة_") for c in one_hot_encode(df, ["المدينة"], False)[0])
    standard = scale_columns(df, ["Value"], "StandardScaler", True)[0]["Value"]
    assert abs(standard.mean()) < 1e-9 and abs(standard.std(ddof=0) - 1) < 1e-9
    minmax = scale_columns(df, ["Value", "constant"], "MinMaxScaler", True)[0]["Value"]
    assert (minmax.min(), round(minmax.max(), 9)) == (0, 1)
    with pytest.raises(ValueError):
        one_hot_encode(pd.DataFrame({"id": [str(i) for i in range(600)]}), ["id"], True)


def test_exports_and_pdf():
    df = read_dataset(csv(sample()), "s.csv")
    df.loc[0, "code"] = "=1+1\x01"
    assert read_dataset(df_to_csv_bytes(df), "back.csv").shape == df.shape
    back = pd.read_excel(io.BytesIO(df_to_excel_bytes({"Cleaned Data": df})))
    assert back.shape == df.shape and back.loc[0, "code"] == "=1+1"
    figs = {"خريطة": {"fig": viz.histogram(df, "Value", 10), "source": "Cleaned"}}
    assert figures_to_zip(figs)[0][:2] == b"PK"
    args = (df, df, None, ["removed rows"], [], {})
    assert "removed rows" in build_markdown_report(*args, figs=figs)
    pdf = build_pdf_report(*args, figs=figs, dataset_name="بيانات المبيعات.csv")
    pages = PdfReader(io.BytesIO(pdf)).pages
    assert "Page 1" in pages[0].extract_text() and "removed rows" in "".join(p.extract_text() for p in pages)


def test_csv_encodings_and_delimiters():
    arabic = "الاسم;العمر\nمحمد;20\nأحمد;30\n".encode("cp1256")
    assert read_dataset(arabic, "a.csv").columns.tolist() == ["الاسم", "العمر"]
    assert read_dataset("name\nJosé\nZoë\n".encode("latin-1"), "l.csv")["name"].tolist() == ["José", "Zoë"]
    assert read_dataset(b"words\nhello world\nbye\n", "w.csv").shape == (2, 1)

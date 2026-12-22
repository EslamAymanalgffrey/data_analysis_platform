"""Streamlit session state, dataset versioning and invalidation of outdated outputs.

Rule: every change to the data goes through this module. Each change increases
`data_version` and throws away everything that was generated from the old data.
"""
import streamlit as st

from .helpers import HISTORY_LIMIT, now

PERSISTENT_KEYS = {"page", "source", "upload", "sheet"}


def _defaults():
    return {
        "orig": None, "clean": None, "processed": None, "sig": None, "workbook": None,
        "file_name": "", "sheet_name": None, "data_version": 0, "flash": [],
        "clean_log": [], "prep_log": [], "clean_history": [], "encoding_maps": {},
        "last_scaling": None, "figs": {}, "extra_tables": {}, "artifacts": {},
    }


def init_state():
    """Create all session-state keys once."""
    for key, value in _defaults().items():
        if key not in st.session_state:
            st.session_state[key] = value


def flash(message, kind="success"):
    """Queue a message to show after the next rerun."""
    st.session_state.flash.append((kind, message))


def show_flash():
    for kind, message in st.session_state.flash:
        getattr(st, kind)(message)
    st.session_state.flash = []


def _reset_widgets():
    """Forget widget values that may refer to columns/values that no longer exist."""
    keep = PERSISTENT_KEYS | set(_defaults())
    for key in list(st.session_state.keys()):
        if key not in keep:
            del st.session_state[key]


def _data_changed(changed_sources):
    """Bump the version and drop outputs built from the changed data."""
    ss = st.session_state
    ss.data_version += 1
    ss.artifacts = {}
    for store in ("figs", "extra_tables"):
        stale = [k for k, v in ss[store].items() if v["source"] in changed_sources]
        for key in stale:
            del ss[store][key]
        if stale:
            what = "saved chart(s)" if store == "figs" else "saved analysis table(s)"
            flash(f"{len(stale)} {what} removed because the data changed. Create them again.", "warning")
    _reset_widgets()


def clear_dataset():
    """Remove the dataset and everything derived from it."""
    version = st.session_state.data_version
    for key, value in _defaults().items():
        st.session_state[key] = value
    st.session_state.data_version = version + 1
    _reset_widgets()


def load_new_dataset(df, sig, file_name, sheet, workbook):
    clear_dataset()
    ss = st.session_state
    ss.orig, ss.clean, ss.sig = df, df.copy(), sig
    ss.file_name, ss.sheet_name, ss.workbook = file_name, sheet, workbook


def _drop_processed():
    ss = st.session_state
    if ss.processed is not None:
        ss.processed, ss.prep_log, ss.encoding_maps, ss.last_scaling = None, [], {}, None
        flash("Preprocessed data was reset because the cleaned data changed.", "warning")


def _set_clean(df, log):
    ss = st.session_state
    ss.clean, ss.clean_log = df, log
    _drop_processed()
    _data_changed({"Cleaned", "Preprocessed"})


def apply_clean(new_df, message):
    """Store a cleaned dataframe (refusing empty results), log it and rerun."""
    ss = st.session_state
    if len(new_df) == 0 or new_df.shape[1] == 0:
        st.error("This operation would leave an empty dataset, so it was not applied.")
        return
    if new_df.equals(ss.clean) and list(new_df.dtypes) == list(ss.clean.dtypes):
        st.info("Nothing changed. " + message)
        return
    ss.clean_history.append((ss.clean, list(ss.clean_log)))
    del ss.clean_history[:-HISTORY_LIMIT]
    flash(message, "success")
    _set_clean(new_df.reset_index(drop=True), ss.clean_log + [f"{now()} - {message}"])
    st.rerun()


def undo_clean():
    df, log = st.session_state.clean_history.pop()
    flash("Undid the last cleaning step.")
    _set_clean(df, log)
    st.rerun()


def reset_clean():
    st.session_state.clean_history = []
    flash("Cleaned data reset to the original dataset.")
    _set_clean(st.session_state.orig.copy(), [])
    st.rerun()


def start_preprocessing():
    ss = st.session_state
    ss.processed, ss.prep_log, ss.encoding_maps, ss.last_scaling = ss.clean.copy(), [], {}, None
    flash("Preprocessing started from the cleaned dataset.")
    _data_changed({"Preprocessed"})
    st.rerun()


def commit_processed(new_df, message, scaled_cols=None, mappings=None):
    ss = st.session_state
    if len(new_df) == 0:
        st.error("This operation would leave an empty dataset, so it was not applied.")
        return
    entry = f"{now()} - {message}"
    ss.processed = new_df
    ss.prep_log = ss.prep_log + [entry]
    ss.encoding_maps.update(mappings or {})
    ss.last_scaling = {"entry": entry, "cols": scaled_cols} if scaled_cols else None
    flash(message)
    _data_changed({"Preprocessed"})
    st.rerun()


def current_source():
    ss = st.session_state
    source = ss.get("source", "Cleaned")
    return "Cleaned" if source == "Preprocessed" and ss.processed is None else source


def active_df():
    """Dataset chosen in the sidebar for Explorer / EDA / Visualization."""
    ss = st.session_state
    return {"Original": ss.orig, "Cleaned": ss.clean, "Preprocessed": ss.processed}[current_source()]


def save_figure(title, fig):
    st.session_state.figs[title] = {"fig": fig, "source": current_source()}
    st.session_state.artifacts = {}


def clear_figures():
    st.session_state.figs = {}
    st.session_state.artifacts = {}


def save_table(title, table):
    """Remember an EDA table for the report; reports are rebuilt if it changed."""
    ss = st.session_state
    title = f"{title} [{current_source()} data]"
    old = ss.extra_tables.get(title)
    if old is None or not old["table"].equals(table):
        ss.extra_tables[title] = {"table": table, "source": current_source()}
        ss.artifacts = {}


def set_artifact(name, value):
    """Store a generated download together with the data version it was built from."""
    st.session_state.artifacts[name] = (st.session_state.data_version, value)


def get_artifact(name):
    """Return the download only if it matches the current data version."""
    item = st.session_state.artifacts.get(name)
    return item[1] if item and item[0] == st.session_state.data_version else None

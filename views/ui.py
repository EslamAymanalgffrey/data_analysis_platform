"""Small Streamlit display helpers."""
import streamlit as st


def safe_df(df):
    """Make a dataframe safe to display (mixed-type object columns -> text)."""
    out = df.copy()
    for c in out.columns:
        if out[c].dtype == object and len(out) and out[c].map(type).nunique() > 1:
            out[c] = out[c].where(out[c].isna(), out[c].astype(str))
    return out


def show_df(df, **kwargs):
    """Display a dataframe safely."""
    st.dataframe(safe_df(df), **kwargs)

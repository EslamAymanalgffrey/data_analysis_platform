"""Builders for the seven chart types (pure functions: data in, Plotly figure out)."""
import pandas as pd
import plotly.express as px

from .helpers import free_name, to_num

CHART_TYPES = ["Histogram", "Bar Chart", "Pie Chart", "Box Plot", "Scatter Plot",
               "Line Chart", "Correlation Heatmap"]


def histogram(df, col, bins, color=None, marginal=None, title=""):
    fig = px.histogram(df, x=col, nbins=bins, color=color, marginal=marginal, title=title)
    if marginal is None:
        fig.update_yaxes(title_text="Count")
    return fig


def bar_chart(df, x, y=None, agg="mean", top_n=15, horizontal=False, title=""):
    """y=None counts rows per category. Returns (figure, default title)."""
    if y is None:
        ycol = free_name("Count", [x])
        data = df[x].value_counts().head(top_n).rename_axis(x).reset_index(name=ycol)
    else:
        ycol = free_name(f"{agg.title()} of {y}", [x])
        data = (df.groupby(x, observed=True)[y].agg(agg).sort_values(ascending=False)
                .head(top_n).reset_index(name=ycol))
    default = f"{ycol} by {x}"
    axes = {"x": ycol, "y": x, "orientation": "h"} if horizontal else {"x": x, "y": ycol}
    return px.bar(data, title=title or default, **axes), default


def pie_chart(df, col, weight=None, top_n=8, title=""):
    """Slices beyond top_n are merged into 'Other'."""
    value = free_name("Value", [col])
    if weight is None:
        data = df[col].value_counts().rename_axis(col).reset_index(name=value)
    else:
        data = (df.groupby(col, observed=True)[weight].sum().sort_values(ascending=False)
                .reset_index(name=value))
    data = data[data[value] > 0]
    if data.empty:
        raise ValueError("A pie chart needs at least one positive value.")
    data[col] = data[col].astype(str)
    if len(data) > top_n:
        other = pd.DataFrame({col: ["Other"], value: [data[value].iloc[top_n:].sum()]})
        data = pd.concat([data.head(top_n), other])
    return px.pie(data, names=col, values=value, title=title)


def box_plot(df, y, x=None, title=""):
    return px.box(df, x=x, y=y, color=x, title=title)


def scatter_plot(df, x, y, color=None, max_points=20000, title=""):
    data = df.sample(max_points, random_state=42) if len(df) > max_points else df
    return px.scatter(data, x=x, y=y, color=color, opacity=0.7, title=title)


def line_chart(df, x, ys, agg="mean", title=""):
    data = df[[x] + ys].dropna(subset=[x])
    if data.empty:
        raise ValueError(f"'{x}' has no values to plot.")
    if agg != "none":
        names = [free_name(y, [x]) for y in ys]
        data = data.groupby(x, observed=True)[ys].agg(agg).reset_index()
        ys = names
    data = data.sort_values(x)
    fig = px.line(data, x=x, y=ys, markers=len(data) <= 100, title=title)
    fig.update_layout(yaxis_title=", ".join(ys))
    return fig


def correlation_heatmap(df, cols, method="pearson", title=""):
    corr = df[cols].apply(to_num).corr(method=method)
    return px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                     aspect="auto", title=title)

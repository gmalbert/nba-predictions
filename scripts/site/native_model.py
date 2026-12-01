"""Render the precomputed model evaluations with Streamlit's native widgets."""

from contextlib import nullcontext
import json

import pandas as pd
import plotly.io as pio
import streamlit as st

from snapshots import inventory, load


def render(nodes):
    for index, node in enumerate(nodes):
        kind = node["kind"]
        if kind == "columns":
            groups = node["columns"]
            metrics = any(groups) and all(child["kind"] == "metric" for group in groups for child in group)
            with st.container(key=f"bb-scorecard-{index}") if metrics else nullcontext():
                for column, children in zip(st.columns(node["widths"], gap=node["gap"]), groups):
                    with column:
                        render(children)
        elif kind == "heading":
            heading = st.title if node["level"] == 1 else st.subheader
            heading(node["text"])
        elif kind in {"markdown", "caption"}:
            getattr(st, kind)(node["text"], unsafe_allow_html=node.get("html", False))
        elif kind == "alert":
            getattr(st, node["tone"])(node["text"])
        elif kind == "metric":
            options = {key: value for key, value in node.items() if key != "kind"}
            st.metric(**options)
        elif kind == "chart":
            st.plotly_chart(pio.from_json(json.dumps(node["figure"])), width="stretch", config=node["config"])
        elif kind == "dataframe":
            st.dataframe(pd.DataFrame(**node["table"]), width="stretch", hide_index=node["hideIndex"])
        else:
            raise ValueError(f"Unsupported model result: {kind}")


st.title("Model Performance")
st.caption("Accuracy, calibration, and feature importance for the game outcome models.")
with st.container(border=True, key="bb-page-filters"):
    model_col, season_col = st.columns(2)
    with model_col:
        model = st.selectbox("Model", inventory["models"])
    with season_col:
        season = st.selectbox("Evaluation Season", inventory["seasons"][::-1])

base = load(f"model/{season}/base.json")
feature = load(f"model/{season}/{inventory['models'].index(model)}.json")
split = base["insertAt"]
# The snapshot starts with a title and its description, shown above the filters.
render(base["main"][2:split] + feature + base["main"][split:])

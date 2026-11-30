"""Render the precomputed model evaluations with Streamlit's native widgets."""

import pandas as pd
import plotly.io as pio
import json
import streamlit as st

from snapshots import inventory, load


def render(nodes):
    for node in nodes:
        kind = node["kind"]
        if kind == "columns":
            columns = st.columns(node["widths"], gap=node["gap"])
            for column, children in zip(columns, node["columns"]):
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


with st.sidebar:
    st.image("data_files/logo.png", width=200)
    st.markdown("---")
    model = st.selectbox("Model", inventory["models"])
    season = st.selectbox("Evaluation Season", inventory["seasons"][::-1])
    st.markdown("---")

base = load(f"model/{season}/base.json")
feature = load(f"model/{season}/{inventory['models'].index(model)}.json")
split = base["insertAt"]
render(base["main"][:split] + feature + base["main"][split:])

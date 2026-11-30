"""Collect model evaluation output while the Python models run during the build."""

import json


class Block:
    def __init__(self, children):
        self.children = children

    def __enter__(self):
        _stack.append(self.children)
        return self

    def __exit__(self, *exc):
        _stack.pop()

    def metric(self, *args, **kwargs):
        with self:
            metric(*args, **kwargs)


_main = []
_sidebar = []
_stack = [_main]
_values = {}
sidebar = Block(_sidebar)


def reset(values=None):
    _main.clear()
    _sidebar.clear()
    _stack[:] = [_main]
    _values.clear()
    _values.update(values or {})


def result():
    return {"main": _main}


def emit(kind, **props):
    _stack[-1].append({"kind": kind, **props})


def markdown(text, unsafe_allow_html=False, **kwargs):
    emit("markdown", text=str(text), html=unsafe_allow_html, **kwargs)


def caption(text, **kwargs):
    emit("caption", text=str(text), **kwargs)


def title(text):
    emit("heading", text=str(text), level=1)


def subheader(text):
    emit("heading", text=str(text), level=3)


def image(source, **kwargs):
    emit("image", source=source, **kwargs)


def metric(label, value, delta=None, **kwargs):
    emit("metric", label=label, value=value, delta=delta, **kwargs)


def info(text, **kwargs):
    emit("alert", tone="info", text=str(text), **kwargs)


def columns(spec, gap="small"):
    widths = [1] * spec if isinstance(spec, int) else list(spec)
    blocks = [Block([]) for _ in widths]
    emit("columns", widths=widths, gap=gap, columns=[block.children for block in blocks])
    return blocks


def selectbox(label, options, index=0):
    return _values.get(label, options[index])


def dataframe(data, hide_index=False, **kwargs):
    split = json.loads(data.to_json(orient="split", date_format="iso", double_precision=15))
    emit("dataframe", table=split, hideIndex=hide_index, **kwargs)


def plotly_chart(figure, config=None, **kwargs):
    emit("chart", figure=json.loads(figure.to_json()), config=config or {}, **kwargs)

import json

import js
import numpy as np

_panels = {}


def relu(x):
    return np.maximum(x, 0)


def plot(x, y, style="model", panel=0, title=""):
    """add a curve to a panel; style is target, model, part or kink."""
    p = _panels.setdefault(panel, {"title": "", "lines": []})
    p["title"] = title or p["title"]
    p["lines"].append({"x": np.asarray(x, float).tolist(), "y": np.asarray(y, float).tolist(), "style": style})


def show_plot():
    """draw the panels below each other into the page's canvas."""
    js.showPlot(json.dumps([_panels[k] for k in sorted(_panels)]))
    _panels.clear()

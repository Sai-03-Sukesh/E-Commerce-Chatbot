"""Generate the architecture diagram as an Excalidraw scene.

The original diagram in the README is an Excalidraw drawing (hand-drawn stroke
style, Virgil font, pastel fills). It describes a two-intent bot, which the
system outgrew. This regenerates it for the current six-agent design plus
visual search, keeping the same visual language so the README stays coherent.

Writes `architecture.excalidraw`, which opens at excalidraw.com and exports to
PNG from there.

Usage:
    python make_architecture_diagram.py
"""

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "app" / "resources" / "architecture.excalidraw"

# Palette lifted from the original diagram.
GREEN = "#b2f2bb"
YELLOW = "#ffec99"
BLUE = "#a5d8ff"
PINK = "#ffc9c9"
PURPLE = "#d0bfff"
GREY = "#e9ecef"
STROKE = "#1e1e1e"

elements = []
_seed = [1000]


def _next_seed() -> int:
    _seed[0] += 137
    return _seed[0]


def shape(kind, x, y, w, h, fill, eid, roundness=True):
    elements.append({
        "id": eid, "type": kind, "x": x, "y": y, "width": w, "height": h,
        "angle": 0, "strokeColor": STROKE, "backgroundColor": fill,
        "fillStyle": "solid", "strokeWidth": 2, "strokeStyle": "solid",
        "roughness": 1, "opacity": 100, "groupIds": [], "frameId": None,
        "roundness": {"type": 3} if roundness else None,
        "seed": _next_seed(), "version": 1, "versionNonce": _next_seed(),
        "isDeleted": False, "boundElements": [], "updated": 1,
        "link": None, "locked": False,
    })


def label(text, x, y, w, h, eid, size=20):
    """Text centred in the box at (x, y, w, h)."""
    lines = text.split("\n")
    line_h = size * 1.25
    total_h = line_h * len(lines)
    elements.append({
        "id": eid, "type": "text", "x": x, "y": y + (h - total_h) / 2,
        "width": w, "height": total_h, "angle": 0, "strokeColor": STROKE,
        "backgroundColor": "transparent", "fillStyle": "solid",
        "strokeWidth": 2, "strokeStyle": "solid", "roughness": 1,
        "opacity": 100, "groupIds": [], "frameId": None, "roundness": None,
        "seed": _next_seed(), "version": 1, "versionNonce": _next_seed(),
        "isDeleted": False, "boundElements": [], "updated": 1, "link": None,
        "locked": False, "text": text, "fontSize": size,
        "fontFamily": 1,               # 1 = Virgil, the hand-drawn face
        "textAlign": "center", "verticalAlign": "middle",
        "containerId": None, "originalText": text, "lineHeight": 1.25,
    })


def box(text, x, y, w, h, fill, tag, size=20, kind="rectangle"):
    shape(kind, x, y, w, h, fill, f"{tag}-box")
    label(text, x, y, w, h, f"{tag}-txt", size)


def arrow(x1, y1, x2, y2, tag, dashed=False):
    elements.append({
        "id": f"{tag}-arr", "type": "arrow", "x": x1, "y": y1,
        "width": x2 - x1, "height": y2 - y1, "angle": 0,
        "strokeColor": STROKE, "backgroundColor": "transparent",
        "fillStyle": "solid", "strokeWidth": 2,
        "strokeStyle": "dashed" if dashed else "solid",
        "roughness": 1, "opacity": 100, "groupIds": [], "frameId": None,
        "roundness": {"type": 2}, "seed": _next_seed(), "version": 1,
        "versionNonce": _next_seed(), "isDeleted": False, "boundElements": [],
        "updated": 1, "link": None, "locked": False,
        "points": [[0, 0], [x2 - x1, y2 - y1]],
        "lastCommittedPoint": None, "startBinding": None, "endBinding": None,
        "startArrowhead": None, "endArrowhead": "arrow",
    })


# ---------------------------------------------------------------- layout
COL_IN, COL_ROUTER, COL_AGENT, COL_LLM, COL_OUT = 60, 430, 880, 1420, 1860
AGENT_W, AGENT_H = 300, 78
ROUTER_MID = 560

# Input
box("User's Query", COL_IN, ROUTER_MID - 55, 290, 110, GREEN, "query")
arrow(COL_IN + 300, ROUTER_MID, COL_ROUTER - 12, ROUTER_MID, "q2r")

# Router
box("semantic\nrouter", COL_ROUTER, ROUTER_MID - 95, 320, 190, YELLOW,
    "router", kind="diamond")

# Six agents. The data source is captioned under each box rather than drawn as
# a separate node -- separate boxes landed in the path of the agent-to-LLM
# arrows and read as clutter.
agents = [
    ("faq_chain", 120, "ChromaDB - 160 policy Q&As"),
    ("sql_chain", 250, "SQLite - 8.7k products"),
    ("product_qa", 380, "ChromaDB - 20.5k reviews"),
    ("compare", 510, "SQLite - two sides"),
    ("recommend", 640, "SQLite - need to criteria"),
    ("small_talk", 770, "no retrieval"),
]
for name, y, source in agents:
    tag = name.replace("_", "")
    box(name, COL_AGENT, y, AGENT_W, AGENT_H, BLUE, tag)
    label(source, COL_AGENT, y + AGENT_H + 2, AGENT_W, 26, f"{tag}-src", 13)
    arrow(COL_ROUTER + 330, ROUTER_MID, COL_AGENT - 12, y + AGENT_H / 2, f"r2{tag}")
    arrow(COL_AGENT + AGENT_W + 10, y + AGENT_H / 2, COL_LLM - 10,
          ROUTER_MID - 30 + (y - 445) * 0.10, f"{tag}2llm")

# LLM
shape("ellipse", COL_LLM, ROUTER_MID - 150, 300, 300, PINK, "llm-box")
label("LLM", COL_LLM, ROUTER_MID - 150, 300, 300, "llm-txt", 24)

# Output
box("response", COL_OUT, ROUTER_MID - 55, 290, 110, GREEN, "resp")
arrow(COL_LLM + 300, ROUTER_MID, COL_OUT - 12, ROUTER_MID, "llm2resp")

# Visual search lane
VS_Y = 980
box("product photo", COL_IN, VS_Y, 290, 110, GREEN, "photo")
arrow(COL_IN + 300, VS_Y + 55, COL_ROUTER - 12, VS_Y + 55, "p2clip")
box("CLIP\nimage search", COL_ROUTER, VS_Y, 320, 110, PURPLE, "clip")
box("8.7k product\nimage vectors", COL_AGENT, VS_Y + 12, 260, 86, GREY, "imgdb", 15)
arrow(COL_ROUTER + 330, VS_Y + 55, COL_AGENT - 12, VS_Y + 55, "clip2db")
arrow(COL_AGENT + 270, VS_Y + 55, COL_OUT + 145, VS_Y + 55, "clip2resp")
arrow(COL_OUT + 145, VS_Y + 45, COL_OUT + 145, ROUTER_MID + 68, "up2resp")

# Notes
label("no LLM call -- local MiniLM embeddings", COL_ROUTER - 30, ROUTER_MID + 112,
      380, 30, "routernote", 14)
label("no LLM call -- CLIP vectors only", COL_ROUTER - 10, VS_Y + 120,
      360, 30, "clipnote", 14)
label("visual search bypasses the LLM entirely", COL_AGENT + 300, VS_Y + 68,
      440, 26, "bypassnote", 13)

# Title
label("Multi-Agent e-Commerce Chatbot", 560, 1195, 1000, 50, "title", 28)

scene = {
    "type": "excalidraw",
    "version": 2,
    "source": "https://excalidraw.com",
    "elements": elements,
    "appState": {"viewBackgroundColor": "#ffffff", "gridSize": None},
    "files": {},
}

OUT.write_text(json.dumps(scene, indent=1), encoding="utf-8")
print(f"wrote {OUT}  ({len(elements)} elements)")

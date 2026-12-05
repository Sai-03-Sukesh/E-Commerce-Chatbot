"""Carries the rows an agent actually queried through to the UI.

Product cards were originally recovered by parsing links back out of the
finished answer. That made the LLM the transport for structured data, and it
is not reliable at it: asked to render three catalogue rows as markdown, it
paired one product's title with a different product's URL, so the card under
the text showed a different laptop at a different price.

The rows are now handed over directly. The agent stores what it queried, the
UI takes it, and nothing depends on the model copying a URL correctly.

Single-slot and consumed on read, because one chat turn produces one answer.
"""

_rows: list[dict] = []


def set_rows(rows) -> None:
    """Called by an agent with the catalogue rows behind its answer."""
    global _rows
    try:
        _rows = list(rows) if rows is not None else []
    except TypeError:
        _rows = []


def take_rows() -> list[dict]:
    """Read and clear -- a stale turn's rows must never decorate the next one."""
    global _rows
    rows, _rows = _rows, []
    return rows


def clear() -> None:
    global _rows
    _rows = []

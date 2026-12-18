"""Resolve dotted / indexed paths ("shares.last_touch.Search", "segments[0].customers") in tool results."""
from __future__ import annotations

import re

_TOK = re.compile(r"([^.\[\]]+)|\[(\d+)\]")


class PathError(KeyError):
    pass


def resolve(obj, path: str):
    cur = obj
    for name, idx in _TOK.findall(path):
        try:
            cur = cur[int(idx)] if idx else cur[name]
        except (KeyError, IndexError, TypeError) as e:
            raise PathError(f"{path}: {e}") from None
    return cur

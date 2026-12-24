"""Numbers as people should see them: used by the command line, the MCP server and the website."""
from __future__ import annotations

from typing import Any

import numpy as np


def tidy(x: float) -> float:
    """Remove solver noise: 2.000000028 becomes 2.0, but 1/3 stays 0.333333333333.

    A number within 1e-7 (relative, above 1) of one with six decimals becomes that number.
    Others keep 12 digits, because thresholds are often fed back in. The LP solver itself
    is only accurate to about 1e-7, so nothing real is lost."""
    x = float(x)
    if not np.isfinite(x):
        return x
    near = round(x, 6)
    return (near if abs(x - near) <= 1e-7 * max(1.0, abs(x)) else float(f"{x:.12g}")) + 0.0


def plain(o: Any) -> Any:
    """Results as JSON-ready Python values, with tidy numbers."""
    if isinstance(o, dict):
        return {k: plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [plain(v) for v in o]
    if isinstance(o, np.ndarray):
        return plain(o.tolist())
    if isinstance(o, np.generic):
        return plain(o.item())
    return tidy(o) if isinstance(o, float) else o

"""Shared helpers for the engineering calculators.

Every calculator in this package is a *pure function*: plain numbers in,
a JSON-serialisable dict out.  That makes them easy to unit-test, easy to
expose as LLM tools (function calling) and easy to port 1:1 to the browser
engine (web/engine.js), which is checked by tests/test_parity.py.
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional

AIR_DENSITY = 1.204  # kg/m^3, dry air at ~20 °C


class ToolInputError(ValueError):
    """Raised when a calculator receives physically invalid input."""


def speed_of_sound(temp_c: float = 20.0) -> float:
    """Speed of sound in dry air [m/s] (ideal-gas approximation)."""
    return 331.3 * math.sqrt(1.0 + temp_c / 273.15)


def log_grid(f_min: float, f_max: float, points_per_decade: int = 48) -> List[float]:
    """Logarithmically spaced frequency grid, identical in Python and JS."""
    if f_min <= 0 or f_max <= f_min:
        raise ToolInputError("頻率範圍需滿足 0 < f_min < f_max")
    n = int(math.floor(math.log10(f_max / f_min) * points_per_decade + 1e-9))
    return [f_min * 10 ** (i / points_per_decade) for i in range(n + 1)]


def require_positive(**values: Optional[float]) -> None:
    for name, value in values.items():
        if value is None:
            raise ToolInputError(f"缺少必要參數：{name}")
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ToolInputError(f"參數 {name} 必須是大於 0 的數值（收到 {value!r}）")


def r(x: Optional[float], nd: int = 4) -> Optional[float]:
    """Round for display / JSON payloads (None passes through)."""
    if x is None:
        return None
    if not math.isfinite(x):
        return None
    return round(float(x), nd)


def rlist(xs: Iterable[float], nd: int = 4) -> List[Optional[float]]:
    return [r(x, nd) for x in xs]


def db20(x: float) -> float:
    return 20.0 * math.log10(max(x, 1e-12))


def bisect_root(fn, lo: float, hi: float, iters: int = 80) -> float:
    """Bisection on a continuous function with fn(lo) and fn(hi) of opposite sign."""
    f_lo = fn(lo)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        f_mid = fn(mid)
        if (f_mid < 0) == (f_lo < 0):
            lo, f_lo = mid, f_mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def find_f3(mag_db_fn, f_min: float, f_max: float, level_db: float = -3.0) -> Optional[float]:
    """Lowest pass-band edge: scanning downward from f_max, the first frequency
    where the response drops below ``level_db``; refined by bisection.

    Scanning downward makes the result robust to ripple (e.g. peaky alignments).
    """
    grid = log_grid(f_min, f_max, 192)
    prev = grid[-1]
    if mag_db_fn(prev) < level_db:
        return None
    for f in reversed(grid[:-1]):
        if mag_db_fn(f) < level_db:
            return bisect_root(lambda x: mag_db_fn(x) - level_db, f, prev)
        prev = f
    return None


def make_chart(title: str, x: List[float], series: List[Dict], x_label: str,
               y_label: str, log_x: bool = True, extra: Optional[Dict] = None) -> Dict:
    chart = {
        "title": title,
        "x": rlist(x, 4),
        "series": [{"name": s["name"], "y": rlist(s["y"], 4), **({"style": s["style"]} if "style" in s else {})}
                   for s in series],
        "x_label": x_label,
        "y_label": y_label,
        "log_x": log_x,
    }
    if extra:
        chart.update(extra)
    return chart

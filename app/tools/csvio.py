"""CSV ingestion for measurement data (pandas), with forgiving header handling."""
from __future__ import annotations

import io
import re
from typing import Dict, List, Optional, Tuple

import pandas as pd

from .common import ToolInputError

FREQ_NAMES = {"freq", "frequency", "hz", "f", "freq_hz", "frequency_hz", "頻率"}
TIME_NAMES = {"time", "t", "sec", "seconds", "time_s", "t_s", "時間"}
SPECIAL = {"target": "target", "目標": "target", "upper": "upper", "上限": "upper", "lower": "lower", "下限": "lower"}


def read_numeric_table(text: str) -> pd.DataFrame:
    if not text or not text.strip():
        raise ToolInputError("CSV 內容是空的")
    buf = io.StringIO(text)
    try:
        df = pd.read_csv(buf, sep=None, engine="python", comment="#", skipinitialspace=True)
    except Exception as exc:  # pandas raises many error types
        raise ToolInputError(f"無法解析 CSV：{exc}") from exc

    def _is_num(s) -> bool:
        try:
            float(str(s))
            return True
        except ValueError:
            return False

    if all(_is_num(c) for c in df.columns):        # no header row
        df = pd.read_csv(io.StringIO(text), sep=None, engine="python", comment="#", header=None)
        df.columns = [f"col{i}" for i in range(df.shape[1])]
    df.columns = [str(c).strip() for c in df.columns]
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.dropna(axis=1, how="all").dropna(axis=0, how="any")
    if df.empty or df.shape[1] < 1:
        raise ToolInputError("CSV 中沒有數值資料")
    return df


def parse_fr_csv(text: str) -> Tuple[List[float], Dict[str, List[float]], Dict[str, Optional[List[float]]]]:
    """Returns (freqs, units, special) where special has target/upper/lower or None."""
    df = read_numeric_table(text)
    if df.shape[1] < 2:
        raise ToolInputError("頻響 CSV 至少需要「頻率」與一個量測欄位")
    cols = list(df.columns)
    fcol = next((c for c in cols if c.lower() in FREQ_NAMES), cols[0])
    df = df.sort_values(fcol)
    freqs = df[fcol].astype(float).tolist()
    special: Dict[str, Optional[List[float]]] = {"target": None, "upper": None, "lower": None}
    units: Dict[str, List[float]] = {}
    for c in cols:
        if c == fcol:
            continue
        key = SPECIAL.get(c.lower())
        if key:
            special[key] = df[c].astype(float).tolist()
        else:
            units[c] = df[c].astype(float).tolist()
    if not units:
        raise ToolInputError("找不到量測欄位（target/upper/lower 以外的欄位）")
    return freqs, units, special


def parse_signal_csv(text: str, column: Optional[str] = None) -> Tuple[Optional[List[float]], List[float], str]:
    """Returns (times or None, values, column label)."""
    df = read_numeric_table(text)
    cols = list(df.columns)
    tcol = next((c for c in cols if c.lower() in TIME_NAMES), None)
    if tcol is None and len(cols) >= 2:
        first = df[cols[0]]
        if first.is_monotonic_increasing and re.match(r"^(col0|index|idx|n)$", cols[0].lower()) is None:
            # Heuristic: a strictly increasing first column with small uniform steps is time
            diffs = first.diff().dropna()
            if len(diffs) and (diffs > 0).all() and float(diffs.std() or 0) <= 0.01 * float(diffs.mean()):
                tcol = cols[0]
    value_cols = [c for c in cols if c != tcol]
    if column:
        if column not in value_cols:
            raise ToolInputError(f"找不到欄位 {column}（可用欄位：{', '.join(value_cols)}）")
        vcol = column
    else:
        vcol = value_cols[0]
    times = df[tcol].astype(float).tolist() if tcol else None
    return times, df[vcol].astype(float).tolist(), vcol

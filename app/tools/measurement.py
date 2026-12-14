"""Frequency-response (FR) limit checking and batch yield analysis.

Typical production-line acoustic test: every unit's FR is normalised at a
reference frequency (usually 1 kHz), compared with a target curve and a
tolerance mask, and the overall sensitivity is checked separately.
"""
from __future__ import annotations

import math
import statistics
from typing import Dict, List, Optional, Sequence

from .common import ToolInputError, make_chart, r

KB_MEAS = "04_acoustic_measurement"
KB_PROD = "05_production_test"

DEFAULT_MASK: List[Dict[str, float]] = [
    {"f_lo": 100.0, "f_hi": 200.0, "upper_db": 4.0, "lower_db": 4.0},
    {"f_lo": 200.0, "f_hi": 5000.0, "upper_db": 3.0, "lower_db": 3.0},
    {"f_lo": 5000.0, "f_hi": 10000.0, "upper_db": 5.0, "lower_db": 5.0},
]
MAX_CHART_UNITS = 30


def interp_log(freqs: Sequence[float], values: Sequence[float], f: float) -> float:
    """Linear interpolation in log-frequency (freqs ascending)."""
    if f <= freqs[0]:
        return values[0]
    if f >= freqs[-1]:
        return values[-1]
    lo, hi = 0, len(freqs) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if freqs[mid] <= f:
            lo = mid
        else:
            hi = mid
    t = (math.log(f) - math.log(freqs[lo])) / (math.log(freqs[hi]) - math.log(freqs[lo]))
    return values[lo] + t * (values[hi] - values[lo])


def _band_for(f: float, mask: List[Dict[str, float]]) -> Optional[Dict[str, float]]:
    for i, band in enumerate(mask):
        last = i == len(mask) - 1
        if band["f_lo"] <= f < band["f_hi"] or (last and f == band["f_hi"]):
            return band
    return None


def _sample_std(xs: List[float]) -> float:
    return statistics.stdev(xs) if len(xs) >= 2 else 0.0


def _diagnose(fail_points: List[Dict], sens_fail: bool) -> List[str]:
    hints: List[str] = []
    if any(p["f"] < 300 and p["dev"] < 0 for p in fail_points):
        hints.append("低頻不足（<300 Hz）：常見原因為洩漏/密封不良、治具氣密或耳塞配戴，建議檢查組裝氣密與洩壓孔。")
    if any(p["f"] < 300 and p["dev"] > 0 for p in fail_points):
        hints.append("低頻過多：可能是洩壓孔/調音孔堵塞或阻尼不足。")
    if any(1000 <= p["f"] <= 6000 for p in fail_points):
        hints.append("中高頻峰谷偏移（1–6 kHz）：可能與前腔/導管尺寸、阻尼網或單體組裝位置差異有關。")
    if any(p["f"] > 6000 and p["dev"] < 0 for p in fail_points):
        hints.append("高頻衰減（>6 kHz）：可能防塵網/阻尼網堵塞或點膠過多。")
    if sens_fail:
        hints.append("整體靈敏度超出範圍：可能是單體磁路/音圈差異或驅動電路增益問題。")
    return hints


def fr_limit_check(
    freqs: List[float],
    units: Dict[str, List[float]],
    target: Optional[List[float]] = None,
    upper: Optional[List[float]] = None,
    lower: Optional[List[float]] = None,
    mask: Optional[List[Dict[str, float]]] = None,
    normalize_at_hz: Optional[float] = 1000.0,
    sensitivity_tolerance_db: float = 3.0,
) -> Dict:
    """Check one or many measured FR curves against a target + tolerance mask."""
    n = len(freqs)
    if n < 5:
        raise ToolInputError("頻率點數太少（至少需要 5 點）")
    if any(f <= 0 for f in freqs) or any(freqs[i + 1] <= freqs[i] for i in range(n - 1)):
        raise ToolInputError("頻率欄位必須為遞增的正數")
    if not units:
        raise ToolInputError("找不到量測資料欄位")
    for name, ys in units.items():
        if len(ys) != n:
            raise ToolInputError(f"欄位 {name} 的長度與頻率欄位不一致")
        if any(not math.isfinite(v) for v in ys):
            raise ToolInputError(f"欄位 {name} 含有非數值資料")

    names = list(units.keys())
    absolute = upper is not None and lower is not None
    if absolute:
        ref = target if target is not None else [(u + l) / 2 for u, l in zip(upper, lower)]
        ref_source = "target" if target is not None else "limit_midline"
    elif target is not None:
        ref, ref_source = list(target), "target"
    elif len(names) >= 3:
        ref = [statistics.median(units[nm][i] for nm in names) for i in range(n)]
        ref_source = "batch_median"
    else:
        raise ToolInputError("少於 3 組樣品時請提供 target 欄位（或 upper/lower 限制線）")
    mask = mask or DEFAULT_MASK

    do_norm = (not absolute) and normalize_at_hz is not None
    ref_at_norm = interp_log(freqs, ref, normalize_at_hz) if normalize_at_hz else None

    checked = []
    for i, f in enumerate(freqs):
        if absolute:
            checked.append((i, upper[i], lower[i]))
        else:
            band = _band_for(f, mask)
            if band is not None:
                checked.append((i, ref[i] + band["upper_db"], ref[i] - band["lower_db"]))

    unit_rows = []
    norm_curves: Dict[str, List[float]] = {}
    devs_by_unit: Dict[str, List[float]] = {}
    fail_count = [0] * n
    sens_values: List[float] = []
    for nm in names:
        ys = units[nm]
        offset = 0.0
        sens = None
        sens_pass = True
        if normalize_at_hz is not None:
            sens = interp_log(freqs, ys, normalize_at_hz)
            sens_values.append(sens)
            if not absolute and ref_at_norm is not None:
                sens_pass = abs(sens - ref_at_norm) <= sensitivity_tolerance_db
            if do_norm:
                offset = ref_at_norm - sens
        yn = [v + offset for v in ys]
        norm_curves[nm] = yn
        devs = [yn[i] - ref[i] for i in range(n)]
        devs_by_unit[nm] = devs

        fail_points = []
        worst = None
        for i, up, lo in checked:
            margin_hi = yn[i] - up
            margin_lo = lo - yn[i]
            if worst is None or abs(devs[i]) > abs(worst[1]):
                worst = (freqs[i], devs[i])
            if margin_hi > 0 or margin_lo > 0:
                fail_points.append({"i": i, "f": freqs[i], "dev": devs[i]})
                fail_count[i] += 1

        ranges = []
        for p in fail_points:
            if ranges and p["i"] == ranges[-1]["_last"] + 1:
                ranges[-1]["_last"] = p["i"]
                ranges[-1]["f_end_hz"] = p["f"]
                if abs(p["dev"]) > abs(ranges[-1]["worst_dev_db"]):
                    ranges[-1]["worst_dev_db"] = p["dev"]
            else:
                ranges.append({"_last": p["i"], "f_start_hz": p["f"], "f_end_hz": p["f"],
                               "worst_dev_db": p["dev"]})
        for rg in ranges:
            rg.pop("_last")
            rg["f_start_hz"] = r(rg["f_start_hz"], 1)
            rg["f_end_hz"] = r(rg["f_end_hz"], 1)
            rg["worst_dev_db"] = r(rg["worst_dev_db"], 2)

        passed = not fail_points and sens_pass
        unit_rows.append({
            "unit": nm,
            "pass": passed,
            "sensitivity_db": r(sens, 2),
            "sensitivity_pass": sens_pass,
            "max_abs_dev_db": r(abs(worst[1]), 2) if worst else None,
            "worst_freq_hz": r(worst[0], 1) if worst else None,
            "fail_ranges": ranges,
            "diagnosis": _diagnose(fail_points, not sens_pass) if not passed else [],
        })

    n_pass = sum(1 for u in unit_rows if u["pass"])
    yield_pct = 100.0 * n_pass / len(unit_rows)

    batch = None
    if len(names) >= 2:
        mean_dev = [statistics.fmean(devs_by_unit[nm][i] for nm in names) for i in range(n)]
        std_dev = [_sample_std([devs_by_unit[nm][i] for nm in names]) for i in range(n)]
        sens_stats = None
        if sens_values and not absolute and ref_at_norm is not None:
            mu = statistics.fmean(sens_values)
            sd = _sample_std(sens_values)
            usl = ref_at_norm + sensitivity_tolerance_db
            lsl = ref_at_norm - sensitivity_tolerance_db
            cpk = min(usl - mu, mu - lsl) / (3 * sd) if sd > 0 else None
            sens_stats = {"mean_db": r(mu, 2), "std_db": r(sd, 3), "usl_db": r(usl, 2),
                          "lsl_db": r(lsl, 2), "cpk": r(cpk, 2)}
        worst_idx = max(range(n), key=lambda i: (fail_count[i], -i))
        batch = {
            "n_units": len(names),
            "n_pass": n_pass,
            "yield_pct": r(yield_pct, 1),
            "max_std_db": r(max(std_dev), 3),
            "max_std_freq_hz": r(freqs[max(range(n), key=lambda i: (std_dev[i], -i))], 1),
            # only meaningful when several units fail at the same frequency
            "most_failed_freq_hz": r(freqs[worst_idx], 1) if fail_count[worst_idx] >= 2 else None,
            "max_fails_at_one_freq": fail_count[worst_idx],
            "sensitivity": sens_stats,
            "fail_count_per_freq": fail_count,
            "_mean": mean_dev,
            "_std": std_dev,
        }

    # ------------------------------------------------------------------ chart
    up_line: List[Optional[float]] = [None] * n
    lo_line: List[Optional[float]] = [None] * n
    for i, up, lo in checked:
        up_line[i], lo_line[i] = up, lo
    series = [{"name": "參考曲線" if ref_source != "batch_median" else "參考曲線（批次中位數）",
               "y": ref, "style": "reference"},
              {"name": "上限", "y": up_line, "style": "limit"},
              {"name": "下限", "y": lo_line, "style": "limit"}]
    for row in unit_rows[:MAX_CHART_UNITS]:
        series.append({"name": row["unit"], "y": norm_curves[row["unit"]],
                       "style": "unit_pass" if row["pass"] else "unit_fail"})
    chart = make_chart("頻率響應與 limit mask" + ("（已於 %g Hz 正規化）" % normalize_at_hz if do_norm else ""),
                       freqs, series, "頻率 (Hz)", "SPL (dB)")
    charts = [chart]
    if batch:
        mean_abs = [ref[i] + batch["_mean"][i] for i in range(n)]
        charts.append(make_chart(
            "批次統計：平均 ± 3σ 包絡", freqs,
            [{"name": "平均", "y": mean_abs, "style": "reference"},
             {"name": "+3σ", "y": [mean_abs[i] + 3 * batch["_std"][i] for i in range(n)], "style": "limit"},
             {"name": "-3σ", "y": [mean_abs[i] - 3 * batch["_std"][i] for i in range(n)], "style": "limit"}],
            "頻率 (Hz)", "SPL (dB)"))
        batch.pop("_mean")
        batch.pop("_std")

    notes = []
    if batch:
        notes.append(f"良率 {yield_pct:.1f}%（{n_pass}/{len(unit_rows)}）。")
        if batch["sensitivity"] and batch["sensitivity"]["cpk"] is not None:
            cpk = batch["sensitivity"]["cpk"]
            level = "製程能力充足" if cpk >= 1.33 else ("勉強可接受" if cpk >= 1.0 else "製程能力不足")
            notes.append(f"靈敏度 Cpk ≈ {cpk:.2f}（{level}；常見要求 ≥ 1.33）。")
        if batch["most_failed_freq_hz"]:
            notes.append(f"最常超標的頻點約 {batch['most_failed_freq_hz']:g} Hz"
                         f"（{batch['max_fails_at_one_freq']} 顆在此超標）。")
        elif batch["max_fails_at_one_freq"] == 1:
            notes.append("各頻點最多只有 1 顆超標，沒有共同的失效頻段；請看各顆的失效頻段與可能原因。")
    else:
        notes.append("PASS" if unit_rows[0]["pass"] else "FAIL")

    return {
        "tool": "fr_limit_check",
        "inputs": {"n_points": n, "n_units": len(names), "reference": ref_source,
                   "mode": "absolute_limits" if absolute else "relative_mask",
                   "normalize_at_hz": normalize_at_hz if do_norm else None,
                   "mask": None if absolute else mask,
                   "sensitivity_tolerance_db": sensitivity_tolerance_db},
        "results": {"units": unit_rows, "batch": batch, "yield_pct": r(yield_pct, 1)},
        "interpretation": notes,
        "assumptions": [
            "診斷建議為常見推測方向，需搭配拆解、重測或交叉驗證確認。",
            "批次中位數僅適合作為示範參考；實務上應使用 golden sample 或設計目標曲線。",
        ],
        "references": [KB_PROD, KB_MEAS],
        "charts": charts,
    }

"""Electro-acoustic lumped-parameter models.

* closed_box_response  – sealed enclosure (2nd-order high-pass, Small 1972)
* vented_box_response  – bass-reflex enclosure (4th-order high-pass, Thiele 1971 / Small 1973)
* helmholtz_resonance  – cavity + neck resonator (ports, earbud nozzles, vents)

All models are small-signal, low-frequency approximations (driver voice-coil
inductance, cone break-up and non-linearities are ignored).  The assumptions
are returned with every result so the LLM (and the engineer) can state them.
"""
from __future__ import annotations

import cmath
import math
from typing import Dict, List, Optional

from .common import (
    AIR_DENSITY,
    ToolInputError,
    db20,
    find_f3,
    log_grid,
    make_chart,
    r,
    require_positive,
    speed_of_sound,
)

KB_CLOSED = "01_closed_box"
KB_VENTED = "02_vented_box"
KB_HELMHOLTZ = "03_helmholtz_vents"


# --------------------------------------------------------------------------- #
# Sealed (closed) box
# --------------------------------------------------------------------------- #
def _closed_mag(x: float, q: float) -> float:
    """|H(jx)| of the normalised 2nd-order high-pass, x = f / fc."""
    return x * x / math.sqrt((1.0 - x * x) ** 2 + (x / q) ** 2)


def _closed_f3_ratio(q: float) -> float:
    """f3 / fc for a 2nd-order high-pass with quality factor q (closed form)."""
    a = 1.0 / (q * q) - 2.0
    return math.sqrt((a + math.sqrt(a * a + 4.0)) / 2.0)


def qtc_comment(q: float) -> str:
    if q < 0.55:
        return "過阻尼：暫態響應佳，但低頻較早開始滾降（Qtc≈0.5 為臨界阻尼）。"
    if q < 0.66:
        return "介於 Bessel（Qtc≈0.577）與 Butterworth 之間：低頻平順、暫態良好。"
    if q <= 0.75:
        return "接近 Butterworth（Qtc≈0.707）：通帶最平坦。"
    if q <= 1.0:
        return "低頻開始出現隆起，聽感較飽滿但暫態略差。"
    return "Qtc 大於 1：低頻有明顯峰值（boomy），通常建議加大箱體或改用 Qts 較低的單體。"


def closed_box_response(
    fs_hz: float,
    qts: float,
    vas_l: float,
    vb_l: float,
    qes: Optional[float] = None,
    target_qtc: Optional[float] = None,
    f_min: float = 10.0,
    f_max: float = 1000.0,
) -> Dict:
    """Small-signal response of a driver in a sealed box."""
    require_positive(fs_hz=fs_hz, qts=qts, vas_l=vas_l, vb_l=vb_l)
    alpha = vas_l / vb_l
    k = math.sqrt(1.0 + alpha)
    fc = fs_hz * k
    qtc = qts * k
    f3 = fc * _closed_f3_ratio(qtc)

    peak = None
    if qtc > 1.0 / math.sqrt(2.0):
        u = 1.0 - 1.0 / (2.0 * qtc * qtc)
        peak = {
            "frequency_hz": r(fc / math.sqrt(u), 2),
            "gain_db": r(db20(qtc / math.sqrt(1.0 - 1.0 / (4.0 * qtc * qtc))), 2),
        }

    vb_target = None
    if target_qtc is not None:
        require_positive(target_qtc=target_qtc)
        if target_qtc <= qts:
            raise ToolInputError("目標 Qtc 必須大於單體 Qts（密閉箱只會讓 Q 值上升）")
        vb_target = vas_l / ((target_qtc / qts) ** 2 - 1.0)

    ebp = None
    if qes is not None:
        require_positive(qes=qes)
        ebp = fs_hz / qes

    freqs = log_grid(f_min, f_max, 48)
    mags = [db20(_closed_mag(f / fc, qtc)) for f in freqs]

    notes = [qtc_comment(qtc)]
    if ebp is not None:
        if ebp >= 90:
            notes.append(f"EBP = Fs/Qes ≈ {ebp:.0f}，經驗上偏向適合低音反射箱（僅供參考）。")
        elif ebp <= 50:
            notes.append(f"EBP = Fs/Qes ≈ {ebp:.0f}，經驗上偏向適合密閉箱（僅供參考）。")
        else:
            notes.append(f"EBP = Fs/Qes ≈ {ebp:.0f}，密閉或低音反射皆可考慮。")
    if vb_target is not None:
        notes.append(f"若要達到 Qtc = {target_qtc:g}，箱體淨容積約需 {vb_target:.2f} L。")

    return {
        "tool": "closed_box_response",
        "inputs": {"fs_hz": fs_hz, "qts": qts, "vas_l": vas_l, "vb_l": vb_l,
                   "qes": qes, "target_qtc": target_qtc},
        "results": {
            "alpha": r(alpha, 4),
            "fc_hz": r(fc, 2),
            "qtc": r(qtc, 4),
            "f3_hz": r(f3, 2),
            "peak": peak,
            "ebp": r(ebp, 1),
            "vb_for_target_qtc_l": r(vb_target, 3),
        },
        "interpretation": notes,
        "assumptions": [
            "小訊號集總參數模型：忽略音圈電感、箱體損耗（QA/QL）、吸音棉造成的等效容積變化與非線性。",
            "響應為相對值（通帶 = 0 dB），未包含單體靈敏度與擺放環境（障板、房間）。",
        ],
        "references": [KB_CLOSED],
        "charts": [make_chart(
            "密閉箱頻率響應（相對值）", freqs,
            [{"name": f"密閉箱 Vb={vb_l:g} L（Qtc={qtc:.3f}）", "y": mags}],
            "頻率 (Hz)", "相對響應 (dB)",
            extra={"ref_lines": [{"y": -3, "label": "-3 dB"}]},
        )],
    }


# --------------------------------------------------------------------------- #
# Vented (bass-reflex) box
# --------------------------------------------------------------------------- #
def _vented_coeffs(alpha: float, h: float, qts: float, ql: float):
    sh = math.sqrt(h)
    a1 = (ql + h * qts) / (sh * ql * qts)
    a2 = (h + (alpha + 1.0 + h * h) * ql * qts) / (h * ql * qts)
    a3 = (h * ql + qts) / (sh * ql * qts)
    return a1, a2, a3


def _vented_mag(f: float, f0: float, a1: float, a2: float, a3: float) -> float:
    s = complex(0.0, f / f0)
    s2 = s * s
    s4 = s2 * s2
    return abs(s4 / (s4 + a1 * s2 * s + a2 * s2 + a3 * s + 1.0))


def vented_box_response(
    fs_hz: float,
    qts: float,
    vas_l: float,
    vb_l: float,
    fb_hz: float,
    ql: float = 7.0,
    port_diameter_mm: Optional[float] = None,
    n_ports: int = 1,
    qes: Optional[float] = None,
    temp_c: float = 20.0,
    f_min: float = 10.0,
    f_max: float = 1000.0,
) -> Dict:
    """Small's 4th-order model of a vented box, optional port-length design."""
    require_positive(fs_hz=fs_hz, qts=qts, vas_l=vas_l, vb_l=vb_l, fb_hz=fb_hz, ql=ql)
    alpha = vas_l / vb_l
    h = fb_hz / fs_hz
    f0 = math.sqrt(fs_hz * fb_hz)
    a1, a2, a3 = _vented_coeffs(alpha, h, qts, ql)

    def mag_db(f: float) -> float:
        return db20(_vented_mag(f, f0, a1, a2, a3))

    f3 = find_f3(mag_db, f_min, f_max)
    freqs = log_grid(f_min, f_max, 48)
    mags = [mag_db(f) for f in freqs]

    # Same driver in a sealed box of the same volume, for comparison.
    k = math.sqrt(1.0 + alpha)
    fc, qtc = fs_hz * k, qts * k
    closed = [db20(_closed_mag(f / fc, qtc)) for f in freqs]
    closed_f3 = fc * _closed_f3_ratio(qtc)

    # Pass-band ripple (max gain above f3), useful to spot peaky alignments.
    max_gain = max(mags)

    port = None
    notes: List[str] = []
    if port_diameter_mm is not None:
        require_positive(port_diameter_mm=port_diameter_mm, n_ports=n_ports)
        c = speed_of_sound(temp_c)
        rad = port_diameter_mm / 2000.0  # m
        area = math.pi * rad * rad * n_ports
        vb_m3 = vb_l / 1000.0
        l_eff = c * c * area / ((2.0 * math.pi * fb_hz) ** 2 * vb_m3)
        end_corr = (0.85 + 0.61) * rad  # one flanged end + one free end
        length = l_eff - end_corr
        port = {
            "diameter_mm": port_diameter_mm,
            "n_ports": n_ports,
            "effective_length_mm": r(l_eff * 1000.0, 1),
            "end_correction_mm": r(end_corr * 1000.0, 1),
            "physical_length_mm": r(length * 1000.0, 1),
        }
        if length <= 0:
            notes.append("計算出的導管長度 ≤ 0：管徑相對箱體太大或調諧頻率太高，請縮小管徑。")
        elif length > 0.6 * (vb_m3 ** (1.0 / 3.0)):
            notes.append("導管長度接近或超過箱體邊長的 60%，可能放不進箱體；可改用較小管徑或彎管。")

    if h < 0.8:
        notes.append("調諧比 h = fb/Fs 偏低，低頻延伸較深但需留意 fb 以下的單體行程（建議加次音速濾波）。")
    if max_gain > 1.0:
        notes.append(f"通帶最大增益約 +{max_gain:.1f} dB，低頻有隆起；可降低 fb 或調整箱體容積。")
    if qes is not None:
        require_positive(qes=qes)
        ebp = fs_hz / qes
        if ebp <= 50:
            notes.append(f"EBP ≈ {ebp:.0f} 偏低，經驗上此單體較適合密閉箱（僅供參考）。")
    if f3 is not None and closed_f3 > f3:
        notes.append(f"相較同容積密閉箱（f3≈{closed_f3:.1f} Hz），低音反射箱 f3 約延伸到 {f3:.1f} Hz。")

    return {
        "tool": "vented_box_response",
        "inputs": {"fs_hz": fs_hz, "qts": qts, "vas_l": vas_l, "vb_l": vb_l, "fb_hz": fb_hz,
                   "ql": ql, "port_diameter_mm": port_diameter_mm, "n_ports": n_ports, "qes": qes},
        "results": {
            "alpha": r(alpha, 4),
            "h": r(h, 4),
            "f3_hz": r(f3, 2),
            "max_passband_gain_db": r(max_gain, 2),
            "closed_box_same_volume": {"fc_hz": r(fc, 2), "qtc": r(qtc, 4), "f3_hz": r(closed_f3, 2)},
            "coefficients": {"a1": r(a1, 4), "a2": r(a2, 4), "a3": r(a3, 4)},
            "port": port,
        },
        "interpretation": notes,
        "assumptions": [
            "Small 低音反射箱模型（4 階高通），QL 代表箱體漏氣損耗（未指定時取常見假設值 7）。",
            "導管長度採端點修正 0.85r（法蘭端）+ 0.61r（自由端），忽略導管內壁摩擦與高階管共振。",
            "未評估導管風速與噪音，需以完整模型或實測確認。",
        ],
        "references": [KB_VENTED, KB_HELMHOLTZ],
        "charts": [make_chart(
            "低音反射箱 vs 同容積密閉箱（相對響應）", freqs,
            [{"name": f"低音反射 fb={fb_hz:g} Hz", "y": mags},
             {"name": "同容積密閉箱", "y": closed, "style": "dashed"}],
            "頻率 (Hz)", "相對響應 (dB)",
            extra={"ref_lines": [{"y": -3, "label": "-3 dB"}]},
        )],
    }


# --------------------------------------------------------------------------- #
# Helmholtz resonator
# --------------------------------------------------------------------------- #
END_CORRECTIONS = {
    "flanged_both": 0.85 * 2,      # neck flush with a wall on both ends
    "flanged_one": 0.85 + 0.61,    # one end flush, one end free
    "unflanged_both": 0.61 * 2,    # both ends free (thin tube)
}


def _helmholtz_f(c: float, area: float, volume: float, l_eff: float) -> float:
    return c / (2.0 * math.pi) * math.sqrt(area / (volume * l_eff))


def helmholtz_resonance(
    volume_cc: float,
    neck_diameter_mm: float,
    neck_length_mm: float,
    n_necks: int = 1,
    end_condition: str = "flanged_both",
    temp_c: float = 20.0,
    target_hz: Optional[float] = None,
) -> Dict:
    """Resonance of a cavity + neck (e.g. port, earbud nozzle, vent hole)."""
    require_positive(volume_cc=volume_cc, neck_diameter_mm=neck_diameter_mm,
                     n_necks=n_necks)
    if neck_length_mm is None or neck_length_mm < 0:
        raise ToolInputError("neck_length_mm 必須 ≥ 0（薄板開孔可填 0 或板厚）")
    if end_condition not in END_CORRECTIONS:
        raise ToolInputError("end_condition 必須是 flanged_both / flanged_one / unflanged_both")

    c = speed_of_sound(temp_c)
    rad = neck_diameter_mm / 2000.0
    area = math.pi * rad * rad * n_necks
    volume = volume_cc * 1e-6
    end_corr = END_CORRECTIONS[end_condition] * rad
    l_eff = neck_length_mm / 1000.0 + end_corr
    f = _helmholtz_f(c, area, volume, l_eff)

    mass_a = AIR_DENSITY * l_eff / area           # acoustic mass  [kg/m^4]
    comp_a = volume / (AIR_DENSITY * c * c)       # acoustic compliance [m^5/N]
    wavelength = c / f

    def f_with(vol_cc=volume_cc, d_mm=neck_diameter_mm, l_mm=neck_length_mm):
        rr = d_mm / 2000.0
        return _helmholtz_f(c, math.pi * rr * rr * n_necks, vol_cc * 1e-6,
                            l_mm / 1000.0 + END_CORRECTIONS[end_condition] * rr)

    sensitivity = []
    for label, kw in (("腔體體積", "vol_cc"), ("孔徑", "d_mm"), ("頸長", "l_mm")):
        base = {"vol_cc": volume_cc, "d_mm": neck_diameter_mm, "l_mm": neck_length_mm}[kw]
        lo = f_with(**{kw: base * 0.9})
        hi = f_with(**{kw: base * 1.1})
        sensitivity.append({
            "parameter": label,
            "minus_10pct_hz": r(lo, 1),
            "plus_10pct_hz": r(hi, 1),
            "change_pct": [r((lo / f - 1) * 100, 2), r((hi / f - 1) * 100, 2)],
        })

    notes = []
    max_dim = max(l_eff, volume ** (1.0 / 3.0))
    if max_dim > wavelength / 8.0:
        notes.append("腔體或頸部尺寸已超過波長的 1/8，集總參數假設可能失準，建議改用聲學有限元素（FEM/BEM）或量測確認。")
    if 2000 <= f <= 5000:
        notes.append("共振落在 2–5 kHz（聽覺敏感頻段），需注意峰值大小，可用阻尼網增加聲阻抑制。")

    required_length = None
    if target_hz is not None:
        require_positive(target_hz=target_hz)
        l_needed = area * c * c / ((2.0 * math.pi * target_hz) ** 2 * volume) - end_corr
        required_length = r(l_needed * 1000.0, 2)
        if l_needed <= 0:
            notes.append(f"以目前孔徑無法調到 {target_hz:g} Hz（所需頸長 ≤ 0），需縮小孔徑或加大腔體。")
        else:
            notes.append(f"若要調到 {target_hz:g} Hz，頸長約需 {l_needed*1000:.2f} mm（孔徑不變）。")

    return {
        "tool": "helmholtz_resonance",
        "inputs": {"volume_cc": volume_cc, "neck_diameter_mm": neck_diameter_mm,
                   "neck_length_mm": neck_length_mm, "n_necks": n_necks,
                   "end_condition": end_condition, "temp_c": temp_c, "target_hz": target_hz},
        "results": {
            "resonance_hz": r(f, 1),
            "speed_of_sound_m_s": r(c, 2),
            "neck_area_mm2": r(area * 1e6, 4),
            "end_correction_mm": r(end_corr * 1000.0, 3),
            "effective_length_mm": r(l_eff * 1000.0, 3),
            "acoustic_mass_kg_m4": r(mass_a, 1),
            "acoustic_compliance_m5_n": float(f"{comp_a:.4e}"),
            "wavelength_mm": r(wavelength * 1000.0, 1),
            "required_neck_length_mm": required_length,
            "sensitivity": sensitivity,
        },
        "interpretation": notes,
        "assumptions": [
            "集總參數模型：f = (c/2π)·√(A/(V·L_eff))，需尺寸遠小於波長。",
            "端點修正：法蘭端 0.85r、自由端 0.61r；忽略黏滯損耗（實際峰值較寬、頻率略低）。",
        ],
        "references": [KB_HELMHOLTZ],
        "charts": [],
    }

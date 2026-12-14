"""Design Rule Check (DRC) for acoustic / WPT design parameters.

Like a layout DRC in IC design: deterministic rules run on top of the physics
models and produce findings with a severity.  The result follows the
`ReviewReport` schema (app/schemas.py); in LLM mode the model only adds a
narrative on top of these numbers - it never recomputes them.
"""
from __future__ import annotations

from typing import Dict, List

from .acoustics import closed_box_response, helmholtz_resonance, vented_box_response
from .common import ToolInputError
from .wpt import wireless_power_link

QI_RANGES = {
    "qi_v1": (110.0, 205.0, "Qi v1.x（BPP/EPP）常見操作頻率約 110–205 kHz"),
    "qi2_mpp": (360.0, 360.0, "Qi2 MPP 固定操作於 360 kHz"),
}


def _finding(fid: str, severity: str, title: str, detail: str, value=None, limit=None,
             reference: str = "") -> Dict:
    return {"id": fid, "severity": severity, "title": title, "detail": detail,
            "value": value, "limit": limit, "reference": reference}


def _verdict(findings: List[Dict]) -> str:
    sev = {f["severity"] for f in findings}
    if "error" in sev:
        return "fail"
    if "warning" in sev:
        return "warning"
    return "pass"


def design_review(spec: Dict) -> Dict:
    spec = dict(spec or {})
    kind = spec.pop("type", None)
    findings: List[Dict] = []
    missing: List[str] = []
    recs: List[str] = []

    if kind == "closed_box":
        target_f3 = spec.pop("target_f3_hz", None)
        calc = closed_box_response(**{k: v for k, v in spec.items()
                                      if k in ("fs_hz", "qts", "vas_l", "vb_l", "qes")})
        res = calc["results"]
        q = res["qtc"]
        if q > 1.0:
            findings.append(_finding("CB-Q-HIGH", "warning", "Qtc 偏高", "低頻有峰值、暫態較差。",
                                     q, "≤ 1.0", "01_closed_box"))
            if spec["qts"] < 0.707:
                vb_need = spec["vas_l"] / ((0.707 / spec["qts"]) ** 2 - 1.0)
                recs.append(f"加大箱體以降低 Qtc；Qtc = 0.707 約需 {vb_need:.1f} L。")
            else:
                recs.append("此單體 Qts ≥ 0.707，密閉箱無法得到平坦響應，建議更換單體或改用其他設計。")
        elif q < 0.5:
            findings.append(_finding("CB-Q-LOW", "info", "Qtc 偏低（過阻尼）", "暫態佳但低頻提早滾降。",
                                     q, "≥ 0.5", "01_closed_box"))
        else:
            findings.append(_finding("CB-Q-OK", "info", "Qtc 在常見範圍", "0.5–1.0 之間。", q, "0.5–1.0",
                                     "01_closed_box"))
        if res["ebp"] is not None and res["ebp"] >= 90:
            findings.append(_finding("CB-EBP", "warning", "EBP 偏高", "經驗上較適合低音反射設計（僅供參考）。",
                                     res["ebp"], "< 90", "01_closed_box"))
        if res["ebp"] is None:
            missing.append("qes（用於計算 EBP，判斷適合密閉或低音反射）")
        if target_f3 is not None:
            if res["f3_hz"] > target_f3:
                findings.append(_finding("CB-F3", "error", "f3 未達規格",
                                         f"計算 f3 = {res['f3_hz']} Hz，高於目標 {target_f3} Hz。",
                                         res["f3_hz"], f"≤ {target_f3}", "01_closed_box"))
                recs.append("可加大箱體、選用 Fs 更低的單體，或評估低音反射設計。")
            else:
                findings.append(_finding("CB-F3", "info", "f3 符合規格", "", res["f3_hz"], f"≤ {target_f3}",
                                         "01_closed_box"))
        else:
            missing.append("target_f3_hz（低頻延伸規格）")

    elif kind == "vented_box":
        target_f3 = spec.pop("target_f3_hz", None)
        calc = vented_box_response(**{k: v for k, v in spec.items()
                                      if k in ("fs_hz", "qts", "vas_l", "vb_l", "fb_hz", "ql",
                                               "port_diameter_mm", "n_ports", "qes")})
        res = calc["results"]
        if res["max_passband_gain_db"] > 1.0:
            findings.append(_finding("VB-RIPPLE", "warning", "通帶有低頻隆起",
                                     "響應峰值超過 +1 dB。", res["max_passband_gain_db"], "≤ +1 dB",
                                     "02_vented_box"))
            recs.append("降低 fb 或加大箱體可減少隆起。")
        port = res["port"]
        if port is None:
            missing.append("port_diameter_mm（導管尺寸，用於計算長度）")
        elif port["physical_length_mm"] is not None and port["physical_length_mm"] <= 0:
            findings.append(_finding("VB-PORT-NEG", "error", "導管長度不可行",
                                     "計算長度 ≤ 0。", port["physical_length_mm"], "> 0", "02_vented_box"))
            recs.append("縮小導管直徑或降低調諧頻率。")
        if spec.get("qes"):
            ebp = spec["fs_hz"] / spec["qes"]
            if ebp <= 50:
                findings.append(_finding("VB-EBP", "warning", "EBP 偏低",
                                         "經驗上較適合密閉箱（僅供參考）。", round(ebp, 1), "> 50",
                                         "02_vented_box"))
        if target_f3 is not None and res["f3_hz"] is not None:
            ok = res["f3_hz"] <= target_f3
            findings.append(_finding("VB-F3", "info" if ok else "error",
                                     "f3 符合規格" if ok else "f3 未達規格", "", res["f3_hz"],
                                     f"≤ {target_f3}", "02_vented_box"))
        for txt in calc["interpretation"]:
            if "長度接近或超過" in txt:
                findings.append(_finding("VB-PORT-FIT", "warning", "導管可能放不進箱體", txt,
                                         port["physical_length_mm"] if port else None, None, "02_vented_box"))

    elif kind == "wpt":
        standard = spec.pop("standard", None)
        calc = wireless_power_link(**{k: v for k, v in spec.items()
                                      if k in ("l1_uh", "l2_uh", "k", "f_khz", "q1", "q2", "r1_ohm",
                                               "r2_ohm", "rl_ohm", "v_in_rms", "target_efficiency")})
        res = calc["results"]
        target = spec.get("target_efficiency")
        if target is not None:
            if res["eta_max_pct"] < target * 100:
                findings.append(_finding("WPT-ETA", "error", "效率上限低於目標",
                                         f"η_max = {res['eta_max_pct']}%，需 k ≥ {res.get('k_required_for_target')}。",
                                         res["eta_max_pct"], f"≥ {target*100:.0f}%", "06_wireless_charging"))
                recs.append("改善對位/縮短距離以提高 k，或改用 Litz 線、鐵氧體以提高 Q 值。")
            else:
                findings.append(_finding("WPT-ETA", "info", "效率上限達標", "", res["eta_max_pct"],
                                         f"≥ {target*100:.0f}%", "06_wireless_charging"))
        else:
            missing.append("target_efficiency（效率目標）")
        if "eta_at_rl_pct" in res:
            ratio = spec["rl_ohm"] / res["rl_opt_ohm"]
            if ratio > 2 or ratio < 0.5:
                findings.append(_finding("WPT-RL", "warning", "負載偏離最佳值",
                                         f"RL/RL,opt = {ratio:.2f}。", spec["rl_ohm"], f"≈ {res['rl_opt_ohm']} Ω",
                                         "06_wireless_charging"))
        if standard in QI_RANGES:
            lo, hi, desc = QI_RANGES[standard]
            f = spec["f_khz"]
            if not (lo <= f <= hi):
                findings.append(_finding("WPT-FREQ", "warning", "操作頻率與標準不符", desc, f,
                                         f"{lo:g}–{hi:g} kHz" if lo != hi else f"{lo:g} kHz",
                                         "06_wireless_charging"))
        if res["figure_of_merit_kQ"] < 3:
            findings.append(_finding("WPT-FOM", "warning", "k·√(Q1Q2) 偏低",
                                     "FoM < 3 時效率上限通常低於約 50%。", res["figure_of_merit_kQ"], "≥ 3",
                                     "06_wireless_charging"))

    elif kind == "helmholtz":
        tol = spec.pop("diameter_tolerance_pct", None)
        target_band = spec.pop("allowed_band_hz", None)
        calc = helmholtz_resonance(**{k: v for k, v in spec.items()
                                      if k in ("volume_cc", "neck_diameter_mm", "neck_length_mm", "n_necks",
                                               "end_condition", "temp_c", "target_hz")})
        res = calc["results"]
        f = res["resonance_hz"]
        if target_band:
            lo, hi = target_band
            ok = lo <= f <= hi
            findings.append(_finding("HH-BAND", "info" if ok else "error",
                                     "共振頻率在允許範圍" if ok else "共振頻率超出允許範圍",
                                     "", f, f"{lo}–{hi} Hz", "03_helmholtz_vents"))
        if tol:
            d = spec["neck_diameter_mm"]
            f_lo = helmholtz_resonance(**{**{k: v for k, v in spec.items() if k in ("volume_cc", "neck_length_mm", "n_necks", "end_condition", "temp_c")}, "neck_diameter_mm": d * (1 - tol / 100)})["results"]["resonance_hz"]
            f_hi = helmholtz_resonance(**{**{k: v for k, v in spec.items() if k in ("volume_cc", "neck_length_mm", "n_necks", "end_condition", "temp_c")}, "neck_diameter_mm": d * (1 + tol / 100)})["results"]["resonance_hz"]
            spread = (f_hi - f_lo) / f * 100
            sev = "warning" if spread > 10 else "info"
            findings.append(_finding("HH-TOL", sev, "孔徑公差造成的頻率變異",
                                     f"孔徑 ±{tol}% → 共振 {f_lo}–{f_hi} Hz（變異 {spread:.1f}%）。",
                                     round(spread, 1), "≤ 10%", "03_helmholtz_vents"))
            if sev == "warning":
                recs.append("收緊孔徑公差，或以阻尼網降低共振峰對公差的敏感度。")
        else:
            missing.append("diameter_tolerance_pct（孔徑製造公差，用於估計頻率變異）")
        for txt in calc["interpretation"]:
            if "集總參數假設" in txt:
                findings.append(_finding("HH-LUMPED", "warning", "集總參數假設可能不成立", txt, None, None,
                                         "03_helmholtz_vents"))
    else:
        raise ToolInputError("type 必須是 closed_box / vented_box / wpt / helmholtz")

    verdict = _verdict(findings)
    n_err = sum(1 for f in findings if f["severity"] == "error")
    n_warn = sum(1 for f in findings if f["severity"] == "warning")
    summary = {"pass": "所有規則通過。", "warning": f"有 {n_warn} 項警告需確認。",
               "fail": f"有 {n_err} 項錯誤、{n_warn} 項警告。"}[verdict]
    return {
        "spec_type": kind,
        "verdict": verdict,
        "summary": summary,
        "key_results": calc["results"],
        "findings": findings,
        "recommendations": recs,
        "missing_info": missing,
        "references": calc["references"],
        "charts": calc.get("charts", []),
    }

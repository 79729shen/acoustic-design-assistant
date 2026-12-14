"""Inductive wireless power transfer (WPT) link calculator.

Series–series (SS) compensated two-coil link operated at resonance.
Key relations (all standard circuit theory):

    M        = k·sqrt(L1·L2)
    C1, C2   = 1 / (ω²·L1),  1 / (ω²·L2)
    FoM²     = k²·Q1·Q2 = (ωM)² / (R1·R2)
    η(RL)    = (ωM)²·RL / [(R2+RL)·(R1·(R2+RL) + (ωM)²)]
    RL,opt   = R2·sqrt(1 + FoM²)
    η_max    = FoM² / (1 + sqrt(1 + FoM²))²   ( = (s-1)/(s+1), s = sqrt(1+FoM²) )
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

from .common import ToolInputError, log_grid, make_chart, r, require_positive

KB_WPT = "06_wireless_charging"


def _eta(w_m_sq: float, r1: float, r2: float, rl: float) -> float:
    return w_m_sq * rl / ((r2 + rl) * (r1 * (r2 + rl) + w_m_sq))


def _eta_max_from_fom_sq(fom_sq: float) -> float:
    return fom_sq / (1.0 + math.sqrt(1.0 + fom_sq)) ** 2


def wireless_power_link(
    l1_uh: float,
    l2_uh: float,
    k: float,
    f_khz: float,
    q1: Optional[float] = None,
    q2: Optional[float] = None,
    r1_ohm: Optional[float] = None,
    r2_ohm: Optional[float] = None,
    rl_ohm: Optional[float] = None,
    v_in_rms: Optional[float] = None,
    target_efficiency: Optional[float] = None,
) -> Dict:
    require_positive(l1_uh=l1_uh, l2_uh=l2_uh, k=k, f_khz=f_khz)
    if k >= 1:
        raise ToolInputError("耦合係數 k 必須介於 0 與 1 之間")
    w = 2.0 * math.pi * f_khz * 1e3
    l1, l2 = l1_uh * 1e-6, l2_uh * 1e-6

    if r1_ohm is None:
        require_positive(q1=q1)
        r1_ohm = w * l1 / q1
    else:
        require_positive(r1_ohm=r1_ohm)
    if r2_ohm is None:
        require_positive(q2=q2)
        r2_ohm = w * l2 / q2
    else:
        require_positive(r2_ohm=r2_ohm)
    q1 = w * l1 / r1_ohm
    q2 = w * l2 / r2_ohm

    m = k * math.sqrt(l1 * l2)
    w_m_sq = (w * m) ** 2
    c1 = 1.0 / (w * w * l1)
    c2 = 1.0 / (w * w * l2)
    fom_sq = k * k * q1 * q2
    fom = math.sqrt(fom_sq)
    eta_max = _eta_max_from_fom_sq(fom_sq)
    rl_opt = r2_ohm * math.sqrt(1.0 + fom_sq)

    results: Dict = {
        "mutual_inductance_uh": r(m * 1e6, 4),
        "c1_nf": r(c1 * 1e9, 3),
        "c2_nf": r(c2 * 1e9, 3),
        "r1_ohm": r(r1_ohm, 4),
        "r2_ohm": r(r2_ohm, 4),
        "q1": r(q1, 2),
        "q2": r(q2, 2),
        "figure_of_merit_kQ": r(fom, 3),
        "eta_max_pct": r(eta_max * 100, 2),
        "rl_opt_ohm": r(rl_opt, 3),
    }
    notes: List[str] = [
        f"效率上限由 k·√(Q1Q2) ≈ {fom:.2f} 決定；此值越大效率越高。",
    ]

    rl_ref = rl_opt
    if rl_ohm is not None:
        require_positive(rl_ohm=rl_ohm)
        rl_ref = rl_ohm
        eta_rl = _eta(w_m_sq, r1_ohm, r2_ohm, rl_ohm)
        zin = r1_ohm + w_m_sq / (r2_ohm + rl_ohm)
        results.update({"eta_at_rl_pct": r(eta_rl * 100, 2), "zin_at_resonance_ohm": r(zin, 3)})
        ratio = rl_ohm / rl_opt
        if ratio > 2 or ratio < 0.5:
            notes.append(f"負載 {rl_ohm:g} Ω 偏離最佳負載 {rl_opt:.2f} Ω 超過 2 倍，效率約 {eta_rl*100:.1f}%（上限 {eta_max*100:.1f}%）；可考慮阻抗匹配或調整 DC-DC 工作點。")
        if v_in_rms is not None:
            require_positive(v_in_rms=v_in_rms)
            p_in = v_in_rms ** 2 / zin
            results.update({"p_in_w": r(p_in, 3), "p_out_w": r(p_in * eta_rl, 3),
                            "i1_rms_a": r(v_in_rms / zin, 4)})

    if target_efficiency is not None:
        if not 0 < target_efficiency < 1:
            raise ToolInputError("target_efficiency 請用 0–1 之間的小數（例如 0.85）")
        s = (1 + target_efficiency) / (1 - target_efficiency)
        k_req = math.sqrt(s * s - 1.0) / math.sqrt(q1 * q2)
        results["k_required_for_target"] = r(k_req, 4)
        if k_req >= 1:
            notes.append(f"在目前 Q 值下，即使 k→1 也無法達到 {target_efficiency*100:.0f}% 效率，需提高線圈 Q 值。")
        elif k < k_req * (1 - 1e-9):
            notes.append(f"要達到 {target_efficiency*100:.0f}% 效率，k 需提升到約 {k_req:.3f}（或提高 Q1·Q2）。")
        else:
            notes.append(f"目前 k={k:g} 已高於達到 {target_efficiency*100:.0f}% 效率所需的 {k_req:.3f}。")

    # Curves: efficiency vs load, and eta_max vs coupling
    rls = log_grid(rl_opt / 20.0, rl_opt * 20.0, 24)
    eta_curve = [_eta(w_m_sq, r1_ohm, r2_ohm, x) * 100 for x in rls]
    ks = log_grid(0.01, 0.9, 24)
    eta_k = [_eta_max_from_fom_sq(kk * kk * q1 * q2) * 100 for kk in ks]

    return {
        "tool": "wireless_power_link",
        "inputs": {"l1_uh": l1_uh, "l2_uh": l2_uh, "k": k, "f_khz": f_khz, "q1": r(q1, 2), "q2": r(q2, 2),
                   "rl_ohm": rl_ohm, "v_in_rms": v_in_rms, "target_efficiency": target_efficiency},
        "results": results,
        "interpretation": notes,
        "assumptions": [
            "串聯–串聯（SS）補償、操作於共振頻率、正弦穩態；R1/R2 應使用操作頻率下的交流電阻（含集膚/鄰近效應）。",
            "未包含整流器、DC-DC、鐵氧體與金屬異物損耗；實際系統效率會低於此上限。",
        ],
        "references": [KB_WPT],
        "charts": [
            make_chart("效率 vs 負載電阻", rls, [{"name": "η(RL) %", "y": eta_curve}],
                       "負載 RL (Ω)", "效率 (%)",
                       extra={"ref_lines_x": [{"x": r(rl_opt, 4), "label": "RL,opt"}],
                              "marker": {"x": r(rl_ref, 4)}}),
            make_chart("最大效率 vs 耦合係數 k", ks, [{"name": "η_max %", "y": eta_k}],
                       "耦合係數 k", "最大效率 (%)",
                       extra={"marker": {"x": k}}),
        ],
    }

"""Tool registry: one place that maps tool names -> python function + JSON Schema.

The same JSON Schemas are sent to the LLM (OpenAI `tools` / Anthropic
`input_schema`) and used by the web UI to render calculator forms, so the
"physics" side and the "LLM" side can never drift apart.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List

from .acoustics import closed_box_response, helmholtz_resonance, vented_box_response
from .common import ToolInputError
from .measurement import fr_limit_check
from .review import design_review
from .signal import analyze_signal
from .wpt import wireless_power_link


def _num(desc: str, minimum: float | None = None, maximum: float | None = None) -> Dict[str, Any]:
    s: Dict[str, Any] = {"type": "number", "description": desc}
    if minimum is not None:
        s["exclusiveMinimum"] = minimum
    if maximum is not None:
        s["exclusiveMaximum"] = maximum
    return s


TOOL_SPECS: List[Dict[str, Any]] = [
    {
        "name": "closed_box_response",
        "description": "密閉箱（sealed/closed box）揚聲器低頻響應計算：由 Thiele-Small 參數與箱體容積求 fc、Qtc、f3 與頻率響應曲線。"
                       "Use for any question about a driver in a sealed enclosure.",
        "parameters": {
            "type": "object",
            "properties": {
                "fs_hz": _num("單體自由空氣共振頻率 Fs (Hz)", 0),
                "qts": _num("單體總 Q 值 Qts", 0),
                "vas_l": _num("等效順性容積 Vas (公升 L)", 0),
                "vb_l": _num("箱體淨容積 Vb (公升 L)", 0),
                "qes": _num("電氣 Q 值 Qes（選填，用於 EBP）", 0),
                "target_qtc": _num("目標 Qtc（選填，反推所需箱體容積）", 0),
            },
            "required": ["fs_hz", "qts", "vas_l", "vb_l"],
        },
    },
    {
        "name": "vented_box_response",
        "description": "低音反射箱（bass-reflex / vented / 倒相箱）響應計算（Small 4 階模型），可同時計算導管長度並與同容積密閉箱比較。",
        "parameters": {
            "type": "object",
            "properties": {
                "fs_hz": _num("單體 Fs (Hz)", 0),
                "qts": _num("單體 Qts", 0),
                "vas_l": _num("Vas (L)", 0),
                "vb_l": _num("箱體淨容積 Vb (L)", 0),
                "fb_hz": _num("箱體調諧頻率 fb (Hz)", 0),
                "ql": _num("箱體漏氣損耗 QL（選填，預設 7）", 0),
                "port_diameter_mm": _num("導管直徑 (mm)（選填，填入後計算導管長度）", 0),
                "n_ports": {"type": "integer", "description": "導管數量（預設 1）", "minimum": 1},
                "qes": _num("Qes（選填）", 0),
            },
            "required": ["fs_hz", "qts", "vas_l", "vb_l", "fb_hz"],
        },
    },
    {
        "name": "helmholtz_resonance",
        "description": "亥姆霍茲共振（Helmholtz resonator）計算：腔體 + 頸部/導管/洩壓孔的共振頻率，含端點修正、公差敏感度與反推頸長。"
                       "適用於耳機前腔+導管、後腔洩壓孔、喇叭導管。",
        "parameters": {
            "type": "object",
            "properties": {
                "volume_cc": _num("腔體體積 (cc = mL = cm³)", 0),
                "neck_diameter_mm": _num("頸部/孔徑直徑 (mm)", 0),
                "neck_length_mm": {"type": "number", "description": "頸部長度 (mm)，薄板開孔可填板厚", "minimum": 0},
                "n_necks": {"type": "integer", "description": "相同孔的數量（預設 1）", "minimum": 1},
                "end_condition": {"type": "string", "enum": ["flanged_both", "flanged_one", "unflanged_both"],
                                  "description": "端點條件（預設 flanged_both）"},
                "target_hz": _num("目標共振頻率（選填，反推所需頸長）", 0),
            },
            "required": ["volume_cc", "neck_diameter_mm", "neck_length_mm"],
        },
    },
    {
        "name": "wireless_power_link",
        "description": "無線充電（感應式 WPT，串聯-串聯補償）鏈路計算：互感、補償電容、最大效率、最佳負載、輸出功率與達成目標效率所需的耦合係數。",
        "parameters": {
            "type": "object",
            "properties": {
                "l1_uh": _num("發射線圈電感 L1 (µH)", 0),
                "l2_uh": _num("接收線圈電感 L2 (µH)", 0),
                "k": _num("耦合係數 k（0–1）", 0, 1),
                "f_khz": _num("操作頻率 (kHz)", 0),
                "q1": _num("發射線圈 Q 值（或改填 r1_ohm）", 0),
                "q2": _num("接收線圈 Q 值（或改填 r2_ohm）", 0),
                "r1_ohm": _num("發射線圈交流電阻 (Ω)", 0),
                "r2_ohm": _num("接收線圈交流電阻 (Ω)", 0),
                "rl_ohm": _num("負載電阻 (Ω)（選填）", 0),
                "v_in_rms": _num("發射端輸入電壓 RMS (V)（選填，需搭配 rl_ohm）", 0),
                "target_efficiency": _num("目標效率（0–1，選填）", 0, 1),
            },
            "required": ["l1_uh", "l2_uh", "k", "f_khz"],
        },
    },
]

# Functions callable by the LLM (search_knowledge_base is added by the agent,
# because it needs access to the knowledge base instance).
TOOL_FUNCTIONS: Dict[str, Callable[..., Dict]] = {
    "closed_box_response": closed_box_response,
    "vented_box_response": vented_box_response,
    "helmholtz_resonance": helmholtz_resonance,
    "wireless_power_link": wireless_power_link,
}

# Additional functions used directly by the REST API / UI.
API_FUNCTIONS: Dict[str, Callable[..., Dict]] = {
    **TOOL_FUNCTIONS,
    "fr_limit_check": fr_limit_check,
    "analyze_signal": analyze_signal,
    "design_review": design_review,
}


def run_tool(name: str, arguments: Dict[str, Any]) -> Dict:
    """Execute a registered tool with argument filtering + friendly errors."""
    if name not in API_FUNCTIONS:
        raise ToolInputError(f"未知的工具：{name}")
    fn = API_FUNCTIONS[name]
    spec = next((s for s in TOOL_SPECS if s["name"] == name), None)
    if spec is not None:
        allowed = set(spec["parameters"]["properties"].keys())
        arguments = {k: v for k, v in (arguments or {}).items() if k in allowed and v is not None}
        missing = [k for k in spec["parameters"].get("required", []) if k not in arguments]
        if missing:
            raise ToolInputError("缺少必要參數：" + "、".join(missing))
    try:
        return fn(**arguments)
    except TypeError as exc:  # unexpected keyword etc.
        raise ToolInputError(f"參數格式錯誤：{exc}") from exc


__all__ = ["TOOL_SPECS", "TOOL_FUNCTIONS", "API_FUNCTIONS", "run_tool", "ToolInputError"]

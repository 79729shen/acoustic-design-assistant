"""Engineering calculators: checked against closed-form / textbook values."""
import math

import numpy as np
import pytest

from app.tools import ToolInputError, run_tool
from app.tools.acoustics import _closed_mag, _vented_coeffs, closed_box_response, helmholtz_resonance, vented_box_response
from app.tools.common import db20
from app.tools.measurement import fr_limit_check
from app.tools.review import design_review
from app.tools.signal import analyze_signal
from app.tools.wpt import _eta, wireless_power_link


def test_closed_box_formulas():
    r = closed_box_response(40, 0.35, 30, 15)["results"]
    assert r["alpha"] == 2.0
    assert r["fc_hz"] == pytest.approx(40 * math.sqrt(3), abs=0.01)
    assert r["qtc"] == pytest.approx(0.35 * math.sqrt(3), abs=1e-4)
    # f3 closed form must agree with the response curve (-3.0103 dB at f3)
    fc, q = 40 * math.sqrt(3), 0.35 * math.sqrt(3)
    assert db20(_closed_mag(r["f3_hz"] / fc, q)) == pytest.approx(-3.0103, abs=0.01)


def test_closed_box_butterworth_f3_equals_fc_and_target_volume():
    res = closed_box_response(40, 0.35, 30, 15, target_qtc=0.707)["results"]
    assert res["vb_for_target_qtc_l"] == pytest.approx(30 / ((0.707 / 0.35) ** 2 - 1), rel=1e-4)
    # Qtc = 1/sqrt(2) -> f3 == fc
    vb = 30 / ((1 / math.sqrt(2) / 0.35) ** 2 - 1)
    r2 = closed_box_response(40, 0.35, 30, vb)["results"]
    assert r2["f3_hz"] == pytest.approx(r2["fc_hz"], abs=0.02)


def test_closed_box_peak_for_q1():
    # Qts chosen so that Qtc = 1 -> peak +1.25 dB at sqrt(2)*fc
    r = closed_box_response(40, 0.5, 30, 10)["results"]     # alpha=3 -> Qtc = 1.0
    assert r["qtc"] == pytest.approx(1.0)
    assert r["peak"]["gain_db"] == pytest.approx(1.25, abs=0.01)
    assert r["peak"]["frequency_hz"] == pytest.approx(r["fc_hz"] * math.sqrt(2), abs=0.05)


def test_vented_b4_alignment():
    a1, a2, a3 = _vented_coeffs(math.sqrt(2), 1.0, math.sin(math.pi / 8), 1e12)   # B4: Qts = 0.3827
    assert a1 == pytest.approx(2.6131, abs=1e-4)
    assert a3 == pytest.approx(2.6131, abs=1e-4)
    assert a2 == pytest.approx(3.4142, abs=1e-4)
    res = vented_box_response(40, math.sin(math.pi / 8), 30, 30 / math.sqrt(2), 40, ql=1e12)["results"]
    assert res["f3_hz"] == pytest.approx(40, abs=0.05)          # B4: f3 = fs
    assert res["max_passband_gain_db"] <= 0.01


def test_vented_port_length_matches_helmholtz():
    res = vented_box_response(30, 0.38, 60, 40, 32, port_diameter_mm=75)["results"]["port"]
    # Re-check with the Helmholtz tool (one flanged + one free end)
    h = helmholtz_resonance(40000, 75, res["physical_length_mm"], end_condition="flanged_one")["results"]
    assert h["resonance_hz"] == pytest.approx(32, abs=0.1)


def test_helmholtz_lumped_equivalence_and_inverse():
    r = helmholtz_resonance(0.2, 2.0, 5.0)["results"]
    f_lumped = 1 / (2 * math.pi * math.sqrt(r["acoustic_mass_kg_m4"] * r["acoustic_compliance_m5_n"]))
    assert f_lumped == pytest.approx(r["resonance_hz"], rel=1e-3)
    inv = helmholtz_resonance(0.2, 2.0, 5.0, target_hz=3000)["results"]["required_neck_length_mm"]
    assert helmholtz_resonance(0.2, 2.0, inv)["results"]["resonance_hz"] == pytest.approx(3000, abs=1.5)  # length rounded to 0.01 mm


def test_wpt_efficiency_and_optimum_load_brute_force():
    res = wireless_power_link(24, 12, 0.3, 140, q1=80, q2=50)["results"]
    w = 2 * math.pi * 140e3
    r1, r2 = w * 24e-6 / 80, w * 12e-6 / 50
    wm2 = (w * 0.3 * math.sqrt(24e-6 * 12e-6)) ** 2
    rls = np.logspace(-3, 3, 200001)
    etas = wm2 * rls / ((r2 + rls) * (r1 * (r2 + rls) + wm2))
    assert res["eta_max_pct"] == pytest.approx(etas.max() * 100, abs=1e-3)
    assert res["rl_opt_ohm"] == pytest.approx(rls[etas.argmax()], rel=1e-3)
    assert res["c1_nf"] == pytest.approx(1 / (w * w * 24e-6) * 1e9, rel=1e-4)


def test_wpt_required_k_roundtrip():
    out = wireless_power_link(10, 10, 0.1, 200, q1=60, q2=40, target_efficiency=0.8)["results"]
    k = out["k_required_for_target"]
    again = wireless_power_link(10, 10, k, 200, q1=60, q2=40)["results"]
    assert again["eta_max_pct"] == pytest.approx(80, abs=0.05)


def test_signal_thd_and_frequency():
    fs, n = 48000, 16384
    t = np.arange(n) / fs
    x = np.sin(2 * np.pi * 1000 * t) + 0.01 * np.sin(2 * np.pi * 2000 * t) + 0.005 * np.sin(2 * np.pi * 3000 * t)
    r = analyze_signal(x.tolist(), fs_hz=fs)["results"]
    assert r["fundamental_hz"] == pytest.approx(1000, abs=0.5)
    assert r["thd_pct"] == pytest.approx(100 * math.hypot(0.01, 0.005), rel=0.02)
    assert r["crest_factor"] == pytest.approx(math.sqrt(2), rel=0.02)

    # Non-coherent tone with known noise: SNR / THD+N must not be limited by window leakage.
    n = 8192
    t = np.arange(n) / fs
    rng = np.random.default_rng(0)
    for noise_rms in (1e-2, 1e-3, 1e-4):
        x = (np.sin(2 * np.pi * 997 * t) + 0.01 * np.sin(2 * np.pi * 1994 * t)
             + rng.normal(0.0, noise_rms, n))
        r = analyze_signal(x.tolist(), fs_hz=fs)["results"]
        true_snr = 10 * math.log10(0.5 / noise_rms ** 2)
        true_thd_n = 100 * math.sqrt(0.01 ** 2 / 2 + noise_rms ** 2) / math.sqrt(0.5)
        assert r["snr_db"] == pytest.approx(true_snr, abs=1.0)
        assert r["thd_n_pct"] == pytest.approx(true_thd_n, rel=0.05)
        assert r["thd_pct"] == pytest.approx(1.0, rel=0.05)


def test_signal_sample_rate_from_rounded_timestamps():
    t = np.round(np.arange(4096) / 48000, 8)
    x = np.sin(2 * np.pi * 1000 * t)
    r = analyze_signal(x.tolist(), times=t.tolist())
    assert r["inputs"]["fs_hz"] == pytest.approx(48000, rel=1e-5)


def test_fr_batch_sample(root):
    from app.tools.csvio import parse_fr_csv
    freqs, units, special = parse_fr_csv((root / "samples" / "fr_batch_20units.csv").read_text())
    res = fr_limit_check(freqs, units, target=special["target"])
    failed = {u["unit"] for u in res["results"]["units"] if not u["pass"]}
    assert failed == {"U07", "U13", "U18"}
    assert res["results"]["yield_pct"] == 85.0
    u07 = next(u for u in res["results"]["units"] if u["unit"] == "U07")
    assert any("低頻不足" in d for d in u07["diagnosis"])


def test_fr_absolute_limits_and_errors():
    f = [100, 200, 500, 1000, 2000, 5000]
    res = fr_limit_check(f, {"A": [90] * 6}, upper=[92] * 6, lower=[88] * 6)
    assert res["results"]["units"][0]["pass"] is True
    with pytest.raises(ToolInputError):
        fr_limit_check(f, {"A": [90] * 6})          # single unit without target
    with pytest.raises(ToolInputError):
        fr_limit_check([1, 2, 2, 3, 4], {"A": [1] * 5}, target=[1] * 5)   # not increasing


@pytest.mark.parametrize("spec,verdict", [
    ({"type": "closed_box", "fs_hz": 40, "qts": 0.5, "vas_l": 40, "vb_l": 10, "qes": 0.55, "target_f3_hz": 60}, "fail"),
    ({"type": "closed_box", "fs_hz": 30, "qts": 0.35, "vas_l": 30, "vb_l": 20, "qes": 0.6, "target_f3_hz": 80}, "pass"),
    ({"type": "wpt", "l1_uh": 10, "l2_uh": 6, "k": 0.15, "f_khz": 360, "q1": 60, "q2": 30, "rl_ohm": 20,
      "target_efficiency": 0.85, "standard": "qi_v1"}, "fail"),
    ({"type": "helmholtz", "volume_cc": 0.2, "neck_diameter_mm": 1.0, "neck_length_mm": 3,
      "diameter_tolerance_pct": 5, "allowed_band_hz": [1500, 2500]}, "pass"),
])
def test_design_review_verdicts(spec, verdict):
    assert design_review(spec)["verdict"] == verdict


def test_run_tool_validation():
    with pytest.raises(ToolInputError):
        run_tool("closed_box_response", {"fs_hz": 40, "qts": 0.3})
    with pytest.raises(ToolInputError):
        run_tool("wireless_power_link", {"l1_uh": 1, "l2_uh": 1, "k": 1.2, "f_khz": 100, "q1": 10, "q2": 10})
    with pytest.raises(ToolInputError):
        run_tool("not_a_tool", {})
    # unknown keys are ignored, not passed to the function
    assert run_tool("helmholtz_resonance", {"volume_cc": 1, "neck_diameter_mm": 2, "neck_length_mm": 3, "foo": 1})

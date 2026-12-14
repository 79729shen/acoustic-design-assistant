"""Sensor / audio signal analysis: RMS, crest factor, FFT peaks, THD, SNR.

Spectral analysis uses a symmetric Hann window and a power-of-two FFT length
so the browser engine (web/engine.js) can reproduce the numbers exactly.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np

from .common import ToolInputError, make_chart, r

KB_SIGNAL = "07_sensor_signal_analysis"
BAND = 3            # bins on each side used to integrate a spectral line (Hann main lobe = ±2)
MAX_FFT = 65536
MAX_PLOT_POINTS = 1024


def _hann(n: int) -> np.ndarray:
    i = np.arange(n, dtype=float)
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * i / (n - 1))


def _band_energy(power: np.ndarray, kc: int) -> float:
    lo = max(1, kc - BAND)
    hi = min(len(power) - 1, kc + BAND)
    return float(power[lo:hi + 1].sum())


def _refine(db: np.ndarray, k: int) -> float:
    """Parabolic interpolation of a spectral peak (in bins)."""
    if k <= 0 or k >= len(db) - 1:
        return float(k)
    a, b, c = db[k - 1], db[k], db[k + 1]
    den = a - 2.0 * b + c
    if den == 0:
        return float(k)
    return k + 0.5 * (a - c) / den


def analyze_signal(
    values: List[float],
    fs_hz: Optional[float] = None,
    times: Optional[List[float]] = None,
    n_harmonics: int = 5,
    label: str = "signal",
) -> Dict:
    x = np.asarray(values, dtype=float)
    if x.size < 64:
        raise ToolInputError("樣本數太少（至少 64 點）")
    if not np.all(np.isfinite(x)):
        raise ToolInputError("訊號含有非數值資料")
    notes: List[str] = []
    if fs_hz is None:
        if times is None or len(times) != x.size:
            raise ToolInputError("請提供取樣率 fs_hz，或提供時間欄位")
        tt = np.asarray(times, dtype=float)
        dts = np.diff(tt)
        # overall span is robust to the rounding of time stamps written to CSV
        dt = float((tt[-1] - tt[0]) / (tt.size - 1))
        if dt <= 0 or np.any(dts <= 0):
            raise ToolInputError("時間欄位必須嚴格遞增")
        fs_hz = 1.0 / dt
        if float(np.max(np.abs(dts - dt))) > 0.01 * dt:
            notes.append("時間間隔不均勻（>1%），FFT 結果可能失真，建議先重新取樣。")
    if fs_hz <= 0:
        raise ToolInputError("取樣率必須大於 0")

    dc = float(x.mean())
    ac = x - dc
    rms = float(math.sqrt(float(np.mean(ac * ac))))
    peak = float(np.max(np.abs(ac)))
    crest = peak / rms if rms > 0 else None

    n_fft = 1 << int(math.floor(math.log2(min(x.size, MAX_FFT))))
    seg = ac[:n_fft]
    win = _hann(n_fft)
    spec = np.fft.rfft(seg * win)
    mag = np.abs(spec)
    power = mag * mag
    amp = 2.0 * mag / float(win.sum())
    amp[0] = mag[0] / float(win.sum())
    db = 20.0 * np.log10(np.maximum(amp, 1e-15))
    df = fs_hz / n_fft
    nyq_bin = len(mag) - 1

    k1 = int(np.argmax(amp[1:]) + 1)
    k1_ref = _refine(db, k1)
    f1 = k1_ref * df
    e1 = _band_energy(power, k1)

    harmonics = []
    e_harm = 0.0
    used = set(range(max(1, k1 - BAND), min(nyq_bin, k1 + BAND) + 1))
    for h in range(2, n_harmonics + 1):
        kc = int(round(h * k1_ref))
        if kc + BAND > nyq_bin:
            break
        lo, hi = max(1, kc - 2), min(nyq_bin, kc + 2)
        kh = lo + int(np.argmax(amp[lo:hi + 1]))
        eh = _band_energy(power, kh)
        e_harm += eh
        used.update(range(max(1, kh - BAND), min(nyq_bin, kh + BAND) + 1))
        harmonics.append({"order": h, "frequency_hz": r(kh * df, 2),
                          "level_dbc": r(10 * math.log10(max(eh, 1e-30) / e1), 2)})

    e_total = float(power[1:].sum())
    e_noise = max(e_total - sum(float(power[k]) for k in used), 1e-30)
    thd = math.sqrt(e_harm / e1) if e1 > 0 else None
    thd_n = math.sqrt(max(e_total - e1, 0.0) / e1) if e1 > 0 else None
    snr = 10 * math.log10(e1 / e_noise) if e1 > 0 else None

    peaks = []
    for k in range(1, nyq_bin):
        if amp[k] > amp[k - 1] and amp[k] >= amp[k + 1]:
            peaks.append(k)
    peaks.sort(key=lambda k: (-amp[k], k))
    top = [{"frequency_hz": r(_refine(db, k) * df, 2), "amplitude": float(f"{amp[k]:.6g}"),
            "level_db_re_fund": r(db[k] - db[k1], 2)} for k in peaks[:5]]

    # Plot data (max-hold decimation keeps narrow peaks visible)
    group = max(1, int(math.ceil(len(db) / MAX_PLOT_POINTS)))
    fx, fy = [], []
    db_rel = db - db[k1]
    for start in range(1, len(db), group):
        stop = min(len(db), start + group)
        j = start + int(np.argmax(db_rel[start:stop]))
        fx.append(j * df)
        fy.append(float(max(db_rel[j], -160.0)))
    n_wave = int(min(x.size, 1000))
    tx = [i / fs_hz * 1000.0 for i in range(n_wave)]

    if thd is not None:
        if thd * 100 > 10:
            notes.append(f"THD ≈ {thd*100:.2f}%，失真明顯；若為振動訊號可能表示非線性、鬆動或撞擊。")
        elif thd * 100 > 1:
            notes.append(f"THD ≈ {thd*100:.2f}%，有可觀測的諧波成分。")
        else:
            notes.append(f"THD ≈ {thd*100:.3f}%，接近純音。")
    if f1 > 0.45 * fs_hz:
        notes.append("主頻接近 Nyquist 頻率，請確認是否有混疊（aliasing）。")

    return {
        "tool": "analyze_signal",
        "inputs": {"label": label, "n_samples": int(x.size), "fs_hz": r(fs_hz, 3),
                   "n_fft": n_fft, "window": "hann", "n_harmonics": n_harmonics},
        "results": {
            "dc_offset": float(f"{dc:.6g}"),
            "rms_ac": float(f"{rms:.6g}"),
            "peak_ac": float(f"{peak:.6g}"),
            "crest_factor": r(crest, 3),
            "frequency_resolution_hz": r(df, 4),
            "fundamental_hz": r(f1, 2),
            "fundamental_amplitude": float(f"{amp[k1]:.6g}"),
            "thd_pct": r(thd * 100 if thd is not None else None, 4),
            "thd_n_pct": r(thd_n * 100 if thd_n is not None else None, 4),
            "snr_db": r(snr, 2),
            "harmonics": harmonics,
            "top_peaks": top,
        },
        "interpretation": notes,
        "assumptions": [
            "使用 Hann 窗（對稱型）與 2 的次方長度 FFT；每條譜線以 ±3 bins 積分能量。",
            "THD = √(ΣP_harmonics / P_fundamental)；SNR 以扣除基頻與諧波後的剩餘能量估計。",
        ],
        "references": [KB_SIGNAL],
        "charts": [
            make_chart("頻譜（相對基頻 dB）", fx, [{"name": "頻譜", "y": fy}], "頻率 (Hz)", "dB re 基頻",
                       log_x=False),
            make_chart("時域波形（前 %d 點）" % n_wave, tx, [{"name": label, "y": x[:n_wave].tolist()}],
                       "時間 (ms)", "數值", log_x=False),
        ],
    }

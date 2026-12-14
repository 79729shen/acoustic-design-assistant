"""Sensor / audio signal analysis: RMS, crest factor, FFT peaks, THD, SNR.

Spectral analysis uses a symmetric 4-term Blackman-Harris window (side lobes
-92 dB) and a power-of-two FFT length so the browser engine (web/engine.js) can
reproduce the numbers exactly. A Hann window was used before, but its leakage
outside a few bins limited the measurable SNR / THD+N to about 43 dB, far below
real audio levels; with Blackman-Harris and +-6 bins per line the floor is about
89 dB for a non-coherent tone.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np

from .common import ToolInputError, make_chart, r

KB_SIGNAL = "07_sensor_signal_analysis"
BAND = 6            # bins on each side used to integrate a spectral line (BH4 main lobe = ±4)
BH4 = (0.35875, 0.48829, 0.14128, 0.01168)
SNR_RELIABLE_DB = 80.0   # above this the estimate approaches the window's leakage floor (~89 dB)
MAX_FFT = 65536
MAX_PLOT_POINTS = 1024


def _window(n: int) -> np.ndarray:
    t = 2.0 * np.pi * np.arange(n, dtype=float) / (n - 1)
    return BH4[0] - BH4[1] * np.cos(t) + BH4[2] * np.cos(2.0 * t) - BH4[3] * np.cos(3.0 * t)


def _band(kc: int, nyq_bin: int) -> List[int]:
    return list(range(max(1, kc - BAND), min(nyq_bin, kc + BAND) + 1))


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
    win = _window(n_fft)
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
    used = set(_band(k1, nyq_bin))
    e1 = float(sum(float(power[k]) for k in sorted(used)))

    harmonics = []
    e_harm = 0.0
    for h in range(2, n_harmonics + 1):
        kc = int(round(h * k1_ref))
        if kc + BAND > nyq_bin:
            break
        lo, hi = max(1, kc - 2), min(nyq_bin, kc + 2)
        kh = lo + int(np.argmax(amp[lo:hi + 1]))
        own = [k for k in _band(kh, nyq_bin) if k not in used]   # bins shared with a lower line stay there
        eh = float(sum(float(power[k]) for k in own))
        e_harm += eh
        used.update(own)
        harmonics.append({"order": h, "frequency_hz": r(kh * df, 2),
                          "level_dbc": r(10 * math.log10(max(eh, 1e-30) / e1), 2)})

    # Noise: every bin that is not the fundamental, a harmonic or the DC/drift region
    # (bins 1..BAND). Bins hidden under the spectral lines are filled with the average
    # noise density, so the estimate covers the whole band from DC to fs/2.
    dc_bins = [k for k in range(1, BAND + 1) if k not in used]
    excluded = used.union(dc_bins)
    rest = [k for k in range(1, nyq_bin + 1) if k not in excluded]
    e_rest = float(sum(float(power[k]) for k in rest))
    n_noise_band = nyq_bin - len(dc_bins)
    e_noise = max(e_rest * n_noise_band / len(rest), 1e-30) if rest else 1e-30
    thd = math.sqrt(e_harm / e1) if e1 > 0 else None
    thd_n = math.sqrt((e_harm + e_noise) / e1) if e1 > 0 else None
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
    if snr is not None and snr > SNR_RELIABLE_DB:
        notes.append(f"SNR 超過約 {SNR_RELIABLE_DB:.0f} dB，已接近 FFT 視窗的洩漏底限（約 89 dB），實際值可能更高；"
                     "高品質音訊的 SNR／THD+N 應以音訊分析儀確認。")
    if k1 < 2 * BAND + 1:
        notes.append("基頻在頻譜上距離 DC 太近（頻率解析度不足），諧波與基頻的能量可能重疊；"
                     "建議增加取樣點數或提高訊號頻率。")
    if f1 > 0.45 * fs_hz:
        notes.append("主頻接近 Nyquist 頻率，請確認是否有混疊（aliasing）。")

    return {
        "tool": "analyze_signal",
        "inputs": {"label": label, "n_samples": int(x.size), "fs_hz": r(fs_hz, 2),
                   "n_fft": n_fft, "window": "blackman-harris-4", "n_harmonics": n_harmonics},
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
            "使用 4 項 Blackman–Harris 窗（旁瓣 −92 dB）與 2 的次方長度 FFT；每條譜線以 ±6 bins 積分能量。",
            "THD = √(ΣP_harmonics / P_fundamental)；雜訊為扣除基頻、諧波與 DC 附近 bins 後的剩餘能量，被譜線遮住的 bins 以平均雜訊密度補回。",
            "THD+N = √((ΣP_harmonics + P_noise) / P_fundamental)；SNR = 10·log10(P_fundamental / P_noise)。",
            "非整數週期訊號的量測底限約 89 dB；SNR 在 80 dB 以內誤差小於 1 dB。",
        ],
        "references": [KB_SIGNAL],
        "charts": [
            make_chart("頻譜（相對基頻 dB）", fx, [{"name": "頻譜", "y": fy}], "頻率 (Hz)", "dB re 基頻",
                       log_x=False),
            make_chart("時域波形（前 %d 點）" % n_wave, tx, [{"name": label, "y": x[:n_wave].tolist()}],
                       "時間 (ms)", "數值", log_x=False),
        ],
    }

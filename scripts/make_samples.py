"""Generate the synthetic sample data used by the demo (deterministic).

All curves/signals are SYNTHETIC - generated from simple formulas with a
fixed random seed - and do not come from any real product.

    python scripts/make_samples.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "samples"


def target_curve(f: np.ndarray, peak_hz: float = 3000.0, peak_db: float = 9.0) -> np.ndarray:
    """In-ear style target shape (synthetic): bass shelf + ear-gain peak + HF roll-off."""
    lf = 6.0 / (1.0 + (f / 120.0) ** 2)
    pinna = peak_db * np.exp(-((np.log10(f) - np.log10(peak_hz)) / 0.16) ** 2)
    dip = -4.0 * np.exp(-((np.log10(f) - np.log10(8500.0)) / 0.04) ** 2)
    hf = -10.0 * np.log10(1.0 + (f / 12000.0) ** 4)
    return 95.0 + lf + pinna + dip + hf


def smooth_noise(rng: np.random.Generator, n: int, sigma: float) -> np.ndarray:
    x = rng.normal(0.0, sigma, n + 6)
    k = np.ones(7) / 7.0
    return np.convolve(x, k, mode="valid")[:n] * np.sqrt(7.0)


def make_fr() -> None:
    rng = np.random.default_rng(2026)
    f = 20.0 * 2.0 ** (np.arange(0, 120) / 12.0)
    target = target_curve(f)
    cols = {"freq_hz": f, "target": target}
    for u in range(1, 21):
        name = f"U{u:02d}"
        offset = rng.normal(0.0, 0.8)
        lf_scale = rng.normal(1.0, 0.05)
        peak_shift = rng.normal(1.0, 0.02)
        y = (95.0 + 6.0 * lf_scale / (1.0 + (f / 120.0) ** 2)
             + 9.0 * np.exp(-((np.log10(f) - np.log10(3000.0 * peak_shift)) / 0.16) ** 2)
             - 4.0 * np.exp(-((np.log10(f) - np.log10(8500.0)) / 0.04) ** 2)
             - 10.0 * np.log10(1.0 + (f / 12000.0) ** 4)
             + offset + smooth_noise(rng, f.size, 0.25))
        if name == "U07":     # assembly leak -> low-frequency loss
            y -= 9.0 / (1.0 + (f / 300.0) ** 2)
        if name == "U13":     # ear-gain peak shifted up and higher (e.g. nozzle / mesh issue)
            y += -9.0 * np.exp(-((np.log10(f) - np.log10(3000.0)) / 0.16) ** 2) \
                 + 13.0 * np.exp(-((np.log10(f) - np.log10(4300.0)) / 0.12) ** 2)
        if name == "U18":     # low sensitivity
            y -= 4.5
        cols[name] = y
    header = ",".join(cols.keys())
    data = np.column_stack(list(cols.values()))
    np.savetxt(OUT / "fr_batch_20units.csv", data, delimiter=",", header=header, comments="", fmt="%.3f")

    single = {"freq_hz": f, "target": target, "DUT": cols["U07"]}
    np.savetxt(OUT / "fr_single_unit.csv", np.column_stack(list(single.values())), delimiter=",",
               header=",".join(single.keys()), comments="", fmt="%.3f")


def make_vibration() -> None:
    rng = np.random.default_rng(7)
    fs, dur = 5000.0, 2.0
    t = np.arange(int(fs * dur)) / fs
    f0 = 120.0  # 7200 rpm fan / motor
    x = (1.0
         + 0.050 * np.sin(2 * np.pi * f0 * t)
         + 0.015 * np.sin(2 * np.pi * 2 * f0 * t + 0.4)
         + 0.006 * np.sin(2 * np.pi * 3 * f0 * t + 1.1)
         + rng.normal(0.0, 0.002, t.size))
    for t_imp in np.arange(0.1, dur, 0.25):       # periodic knocks exciting a 1.6 kHz resonance
        m = t >= t_imp
        tau = t[m] - t_imp
        x[m] += 0.12 * np.exp(-tau / 0.004) * np.sin(2 * np.pi * 1600.0 * tau)
    np.savetxt(OUT / "vibration_accel.csv", np.column_stack([t, x]), delimiter=",",
               header="time_s,accel_z_g", comments="", fmt="%.6f")


def make_audio() -> None:
    rng = np.random.default_rng(11)
    fs, dur = 48000.0, 0.25
    t = np.arange(int(fs * dur)) / fs
    a = 0.5  # Pa
    x = (a * np.sin(2 * np.pi * 1000.0 * t)
         + a * 0.010 * np.sin(2 * np.pi * 2000.0 * t + 0.3)
         + a * 0.0032 * np.sin(2 * np.pi * 3000.0 * t + 0.9)
         + rng.normal(0.0, a * 1e-4, t.size))
    np.savetxt(OUT / "audio_1khz_thd.csv", np.column_stack([t, x]), delimiter=",",
               header="time_s,mic_pa", comments="", fmt="%.8f")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    make_fr()
    make_vibration()
    make_audio()
    print("samples written to", OUT)

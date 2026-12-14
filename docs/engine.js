/*
 * ADA browser engine – a 1:1 JavaScript port of the Python backend's offline
 * features (tokenizer, BM25 + synonym expansion, offline intent router,
 * extractive answers, engineering calculators, FR limit check, signal FFT
 * analysis, design rule check).  Used by the static GitHub Pages demo so the
 * tool works with no server.  tests/test_parity.py runs this file in Node and
 * checks the results against the Python implementation.
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.ADAEngine = factory();
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  // ------------------------------------------------------------------ common
  const AIR_DENSITY = 1.204;
  class ToolInputError extends Error {}

  function speedOfSound(tempC = 20) { return 331.3 * Math.sqrt(1 + tempC / 273.15); }
  function logGrid(fMin, fMax, ppd = 48) {
    if (!(fMin > 0) || !(fMax > fMin)) throw new ToolInputError('頻率範圍需滿足 0 < f_min < f_max');
    const n = Math.floor(Math.log10(fMax / fMin) * ppd + 1e-9);
    const out = [];
    for (let i = 0; i <= n; i++) out.push(fMin * Math.pow(10, i / ppd));
    return out;
  }
  function requirePositive(obj) {
    for (const [name, v] of Object.entries(obj)) {
      if (v === undefined || v === null) throw new ToolInputError(`缺少必要參數：${name}`);
      if (typeof v !== 'number' || !isFinite(v) || v <= 0) throw new ToolInputError(`參數 ${name} 必須是大於 0 的數值（收到 ${v}）`);
    }
  }
  function r(x, nd = 4) {
    if (x === null || x === undefined || !isFinite(x)) return null;
    const p = Math.pow(10, nd);
    return Math.round(x * p) / p;
  }
  const rlist = (xs, nd = 4) => xs.map((x) => (x === null || x === undefined ? null : r(x, nd)));
  const db20 = (x) => 20 * Math.log10(Math.max(x, 1e-12));
  function pyRound(x) { const f = Math.floor(x); const d = x - f; if (d > 0.5) return f + 1; if (d < 0.5) return f; return f % 2 === 0 ? f : f + 1; }
  function bisectRoot(fn, lo, hi, iters = 80) {
    let fLo = fn(lo);
    for (let i = 0; i < iters; i++) {
      const mid = 0.5 * (lo + hi); const fMid = fn(mid);
      if ((fMid < 0) === (fLo < 0)) { lo = mid; fLo = fMid; } else { hi = mid; }
    }
    return 0.5 * (lo + hi);
  }
  function findF3(magDb, fMin, fMax, level = -3) {
    const grid = logGrid(fMin, fMax, 192);
    let prev = grid[grid.length - 1];
    if (magDb(prev) < level) return null;
    for (let i = grid.length - 2; i >= 0; i--) {
      const f = grid[i];
      if (magDb(f) < level) return bisectRoot((x) => magDb(x) - level, f, prev);
      prev = f;
    }
    return null;
  }
  function makeChart(title, x, series, xLabel, yLabel, logX = true, extra = null) {
    const chart = { title, x: rlist(x, 4), series: series.map((s) => Object.assign({ name: s.name, y: rlist(s.y, 4) }, s.style ? { style: s.style } : {})), x_label: xLabel, y_label: yLabel, log_x: logX };
    if (extra) Object.assign(chart, extra);
    return chart;
  }

  // ------------------------------------------------------------- acoustics
  const closedMag = (x, q) => (x * x) / Math.sqrt((1 - x * x) ** 2 + (x / q) ** 2);
  function closedF3Ratio(q) { const a = 1 / (q * q) - 2; return Math.sqrt((a + Math.sqrt(a * a + 4)) / 2); }
  function qtcComment(q) {
    if (q < 0.55) return '過阻尼：暫態響應佳，但低頻較早開始滾降（Qtc≈0.5 為臨界阻尼）。';
    if (q < 0.66) return '介於 Bessel（Qtc≈0.577）與 Butterworth 之間：低頻平順、暫態良好。';
    if (q <= 0.75) return '接近 Butterworth（Qtc≈0.707）：通帶最平坦。';
    if (q <= 1.0) return '低頻開始出現隆起，聽感較飽滿但暫態略差。';
    return 'Qtc 大於 1：低頻有明顯峰值（boomy），通常建議加大箱體或改用 Qts 較低的單體。';
  }
  const fmtG = (v, d) => Number(v.toFixed(d)).toString();

  function closed_box_response({ fs_hz, qts, vas_l, vb_l, qes = null, target_qtc = null, f_min = 10, f_max = 1000 }) {
    requirePositive({ fs_hz, qts, vas_l, vb_l });
    const alpha = vas_l / vb_l; const k = Math.sqrt(1 + alpha);
    const fc = fs_hz * k; const qtc = qts * k; const f3 = fc * closedF3Ratio(qtc);
    let peak = null;
    if (qtc > 1 / Math.sqrt(2)) {
      const u = 1 - 1 / (2 * qtc * qtc);
      peak = { frequency_hz: r(fc / Math.sqrt(u), 2), gain_db: r(db20(qtc / Math.sqrt(1 - 1 / (4 * qtc * qtc))), 2) };
    }
    let vbTarget = null;
    if (target_qtc !== null && target_qtc !== undefined) {
      requirePositive({ target_qtc });
      if (target_qtc <= qts) throw new ToolInputError('目標 Qtc 必須大於單體 Qts（密閉箱只會讓 Q 值上升）');
      vbTarget = vas_l / ((target_qtc / qts) ** 2 - 1);
    }
    let ebp = null;
    if (qes !== null && qes !== undefined) { requirePositive({ qes }); ebp = fs_hz / qes; }
    const freqs = logGrid(f_min, f_max, 48);
    const mags = freqs.map((f) => db20(closedMag(f / fc, qtc)));
    const notes = [qtcComment(qtc)];
    if (ebp !== null) {
      if (ebp >= 90) notes.push(`EBP = Fs/Qes ≈ ${fmtG(ebp, 0)}，經驗上偏向適合低音反射箱（僅供參考）。`);
      else if (ebp <= 50) notes.push(`EBP = Fs/Qes ≈ ${fmtG(ebp, 0)}，經驗上偏向適合密閉箱（僅供參考）。`);
      else notes.push(`EBP = Fs/Qes ≈ ${fmtG(ebp, 0)}，密閉或低音反射皆可考慮。`);
    }
    if (vbTarget !== null) notes.push(`若要達到 Qtc = ${target_qtc}，箱體淨容積約需 ${vbTarget.toFixed(2)} L。`);
    return {
      tool: 'closed_box_response',
      inputs: { fs_hz, qts, vas_l, vb_l, qes, target_qtc },
      results: { alpha: r(alpha, 4), fc_hz: r(fc, 2), qtc: r(qtc, 4), f3_hz: r(f3, 2), peak, ebp: r(ebp, 1), vb_for_target_qtc_l: r(vbTarget, 3) },
      interpretation: notes,
      assumptions: ['小訊號集總參數模型：忽略音圈電感、箱體損耗（QA/QL）、吸音棉造成的等效容積變化與非線性。', '響應為相對值（通帶 = 0 dB），未包含單體靈敏度與擺放環境（障板、房間）。'],
      references: ['01_closed_box'],
      charts: [makeChart('密閉箱頻率響應（相對值）', freqs, [{ name: `密閉箱 Vb=${vb_l} L（Qtc=${qtc.toFixed(3)}）`, y: mags }], '頻率 (Hz)', '相對響應 (dB)', true, { ref_lines: [{ y: -3, label: '-3 dB' }] })],
    };
  }

  function ventedCoeffs(alpha, h, qts, ql) {
    const sh = Math.sqrt(h);
    return [(ql + h * qts) / (sh * ql * qts), (h + (alpha + 1 + h * h) * ql * qts) / (h * ql * qts), (h * ql + qts) / (sh * ql * qts)];
  }
  function ventedMag(f, f0, a1, a2, a3) {
    const x = f / f0; const x2 = x * x;
    const re = x2 * x2 - a2 * x2 + 1; const im = -a1 * x2 * x + a3 * x;
    return (x2 * x2) / Math.sqrt(re * re + im * im);
  }

  function vented_box_response({ fs_hz, qts, vas_l, vb_l, fb_hz, ql = 7, port_diameter_mm = null, n_ports = 1, qes = null, temp_c = 20, f_min = 10, f_max = 1000 }) {
    requirePositive({ fs_hz, qts, vas_l, vb_l, fb_hz, ql });
    const alpha = vas_l / vb_l; const h = fb_hz / fs_hz; const f0 = Math.sqrt(fs_hz * fb_hz);
    const [a1, a2, a3] = ventedCoeffs(alpha, h, qts, ql);
    const magDb = (f) => db20(ventedMag(f, f0, a1, a2, a3));
    const f3 = findF3(magDb, f_min, f_max);
    const freqs = logGrid(f_min, f_max, 48);
    const mags = freqs.map(magDb);
    const k = Math.sqrt(1 + alpha); const fc = fs_hz * k; const qtc = qts * k;
    const closed = freqs.map((f) => db20(closedMag(f / fc, qtc)));
    const closedF3 = fc * closedF3Ratio(qtc);
    const maxGain = Math.max(...mags);
    let port = null; const notes = [];
    if (port_diameter_mm !== null && port_diameter_mm !== undefined) {
      requirePositive({ port_diameter_mm, n_ports });
      const c = speedOfSound(temp_c); const rad = port_diameter_mm / 2000;
      const area = Math.PI * rad * rad * n_ports; const vbM3 = vb_l / 1000;
      const lEff = (c * c * area) / ((2 * Math.PI * fb_hz) ** 2 * vbM3);
      const endCorr = (0.85 + 0.61) * rad; const length = lEff - endCorr;
      port = { diameter_mm: port_diameter_mm, n_ports, effective_length_mm: r(lEff * 1000, 1), end_correction_mm: r(endCorr * 1000, 1), physical_length_mm: r(length * 1000, 1) };
      if (length <= 0) notes.push('計算出的導管長度 ≤ 0：管徑相對箱體太大或調諧頻率太高，請縮小管徑。');
      else if (length > 0.6 * Math.pow(vbM3, 1 / 3)) notes.push('導管長度接近或超過箱體邊長的 60%，可能放不進箱體；可改用較小管徑或彎管。');
    }
    if (h < 0.8) notes.push('調諧比 h = fb/Fs 偏低，低頻延伸較深但需留意 fb 以下的單體行程（建議加次音速濾波）。');
    if (maxGain > 1.0) notes.push(`通帶最大增益約 +${maxGain.toFixed(1)} dB，低頻有隆起；可降低 fb 或調整箱體容積。`);
    if (qes !== null && qes !== undefined) {
      requirePositive({ qes });
      const ebp = fs_hz / qes;
      if (ebp <= 50) notes.push(`EBP ≈ ${fmtG(ebp, 0)} 偏低，經驗上此單體較適合密閉箱（僅供參考）。`);
    }
    if (f3 !== null && closedF3 > f3) notes.push(`相較同容積密閉箱（f3≈${closedF3.toFixed(1)} Hz），低音反射箱 f3 約延伸到 ${f3.toFixed(1)} Hz。`);
    return {
      tool: 'vented_box_response',
      inputs: { fs_hz, qts, vas_l, vb_l, fb_hz, ql, port_diameter_mm, n_ports, qes },
      results: { alpha: r(alpha, 4), h: r(h, 4), f3_hz: r(f3, 2), max_passband_gain_db: r(maxGain, 2), closed_box_same_volume: { fc_hz: r(fc, 2), qtc: r(qtc, 4), f3_hz: r(closedF3, 2) }, coefficients: { a1: r(a1, 4), a2: r(a2, 4), a3: r(a3, 4) }, port },
      interpretation: notes,
      assumptions: ['Small 低音反射箱模型（4 階高通），QL 代表箱體漏氣損耗（未指定時取常見假設值 7）。', '導管長度採端點修正 0.85r（法蘭端）+ 0.61r（自由端），忽略導管內壁摩擦與高階管共振。', '未評估導管風速與噪音，需以完整模型或實測確認。'],
      references: ['02_vented_box', '03_helmholtz_vents'],
      charts: [makeChart('低音反射箱 vs 同容積密閉箱（相對響應）', freqs, [{ name: `低音反射 fb=${fb_hz} Hz`, y: mags }, { name: '同容積密閉箱', y: closed, style: 'dashed' }], '頻率 (Hz)', '相對響應 (dB)', true, { ref_lines: [{ y: -3, label: '-3 dB' }] })],
    };
  }

  const END_CORRECTIONS = { flanged_both: 0.85 * 2, flanged_one: 0.85 + 0.61, unflanged_both: 0.61 * 2 };
  const helmF = (c, area, vol, lEff) => (c / (2 * Math.PI)) * Math.sqrt(area / (vol * lEff));

  function helmholtz_resonance({ volume_cc, neck_diameter_mm, neck_length_mm, n_necks = 1, end_condition = 'flanged_both', temp_c = 20, target_hz = null }) {
    requirePositive({ volume_cc, neck_diameter_mm, n_necks });
    if (neck_length_mm === null || neck_length_mm === undefined || neck_length_mm < 0) throw new ToolInputError('neck_length_mm 必須 ≥ 0（薄板開孔可填 0 或板厚）');
    if (!(end_condition in END_CORRECTIONS)) throw new ToolInputError('end_condition 必須是 flanged_both / flanged_one / unflanged_both');
    const c = speedOfSound(temp_c); const rad = neck_diameter_mm / 2000;
    const area = Math.PI * rad * rad * n_necks; const volume = volume_cc * 1e-6;
    const endCorr = END_CORRECTIONS[end_condition] * rad; const lEff = neck_length_mm / 1000 + endCorr;
    const f = helmF(c, area, volume, lEff);
    const massA = (AIR_DENSITY * lEff) / area; const compA = volume / (AIR_DENSITY * c * c); const wavelength = c / f;
    const fWith = (vol, d, l) => { const rr = d / 2000; return helmF(c, Math.PI * rr * rr * n_necks, vol * 1e-6, l / 1000 + END_CORRECTIONS[end_condition] * rr); };
    const sensitivity = [];
    for (const [label, idx] of [['腔體體積', 0], ['孔徑', 1], ['頸長', 2]]) {
      const base = [volume_cc, neck_diameter_mm, neck_length_mm];
      const lo = base.slice(); lo[idx] *= 0.9; const hi = base.slice(); hi[idx] *= 1.1;
      const fLo = fWith(...lo); const fHi = fWith(...hi);
      sensitivity.push({ parameter: label, minus_10pct_hz: r(fLo, 1), plus_10pct_hz: r(fHi, 1), change_pct: [r((fLo / f - 1) * 100, 2), r((fHi / f - 1) * 100, 2)] });
    }
    const notes = [];
    const maxDim = Math.max(lEff, Math.pow(volume, 1 / 3));
    if (maxDim > wavelength / 8) notes.push('腔體或頸部尺寸已超過波長的 1/8，集總參數假設可能失準，建議改用聲學有限元素（FEM/BEM）或量測確認。');
    if (f >= 2000 && f <= 5000) notes.push('共振落在 2–5 kHz（聽覺敏感頻段），需注意峰值大小，可用阻尼網增加聲阻抑制。');
    let required = null;
    if (target_hz !== null && target_hz !== undefined) {
      requirePositive({ target_hz });
      const lNeeded = (area * c * c) / ((2 * Math.PI * target_hz) ** 2 * volume) - endCorr;
      required = r(lNeeded * 1000, 2);
      if (lNeeded <= 0) notes.push(`以目前孔徑無法調到 ${target_hz} Hz（所需頸長 ≤ 0），需縮小孔徑或加大腔體。`);
      else notes.push(`若要調到 ${target_hz} Hz，頸長約需 ${(lNeeded * 1000).toFixed(2)} mm（孔徑不變）。`);
    }
    return {
      tool: 'helmholtz_resonance',
      inputs: { volume_cc, neck_diameter_mm, neck_length_mm, n_necks, end_condition, temp_c, target_hz },
      results: { resonance_hz: r(f, 1), speed_of_sound_m_s: r(c, 2), neck_area_mm2: r(area * 1e6, 4), end_correction_mm: r(endCorr * 1000, 3), effective_length_mm: r(lEff * 1000, 3), acoustic_mass_kg_m4: r(massA, 1), acoustic_compliance_m5_n: Number(compA.toExponential(4)), wavelength_mm: r(wavelength * 1000, 1), required_neck_length_mm: required, sensitivity },
      interpretation: notes,
      assumptions: ['集總參數模型：f = (c/2π)·√(A/(V·L_eff))，需尺寸遠小於波長。', '端點修正：法蘭端 0.85r、自由端 0.61r；忽略黏滯損耗（實際峰值較寬、頻率略低）。'],
      references: ['03_helmholtz_vents'],
      charts: [],
    };
  }

  // --------------------------------------------------------------------- WPT
  const etaRL = (wM2, r1, r2, rl) => (wM2 * rl) / ((r2 + rl) * (r1 * (r2 + rl) + wM2));
  const etaMaxFromFom2 = (f2) => f2 / (1 + Math.sqrt(1 + f2)) ** 2;

  function wireless_power_link({ l1_uh, l2_uh, k, f_khz, q1 = null, q2 = null, r1_ohm = null, r2_ohm = null, rl_ohm = null, v_in_rms = null, target_efficiency = null }) {
    requirePositive({ l1_uh, l2_uh, k, f_khz });
    if (k >= 1) throw new ToolInputError('耦合係數 k 必須介於 0 與 1 之間');
    const w = 2 * Math.PI * f_khz * 1e3; const l1 = l1_uh * 1e-6; const l2 = l2_uh * 1e-6;
    if (r1_ohm === null || r1_ohm === undefined) { requirePositive({ q1 }); r1_ohm = (w * l1) / q1; } else requirePositive({ r1_ohm });
    if (r2_ohm === null || r2_ohm === undefined) { requirePositive({ q2 }); r2_ohm = (w * l2) / q2; } else requirePositive({ r2_ohm });
    q1 = (w * l1) / r1_ohm; q2 = (w * l2) / r2_ohm;
    const m = k * Math.sqrt(l1 * l2); const wM2 = (w * m) ** 2;
    const c1 = 1 / (w * w * l1); const c2 = 1 / (w * w * l2);
    const fom2 = k * k * q1 * q2; const fom = Math.sqrt(fom2);
    const etaMax = etaMaxFromFom2(fom2); const rlOpt = r2_ohm * Math.sqrt(1 + fom2);
    const results = { mutual_inductance_uh: r(m * 1e6, 4), c1_nf: r(c1 * 1e9, 3), c2_nf: r(c2 * 1e9, 3), r1_ohm: r(r1_ohm, 4), r2_ohm: r(r2_ohm, 4), q1: r(q1, 2), q2: r(q2, 2), figure_of_merit_kQ: r(fom, 3), eta_max_pct: r(etaMax * 100, 2), rl_opt_ohm: r(rlOpt, 3) };
    const notes = [`效率上限由 k·√(Q1Q2) ≈ ${fom.toFixed(2)} 決定；此值越大效率越高。`];
    let rlRef = rlOpt;
    if (rl_ohm !== null && rl_ohm !== undefined) {
      requirePositive({ rl_ohm }); rlRef = rl_ohm;
      const eta = etaRL(wM2, r1_ohm, r2_ohm, rl_ohm); const zin = r1_ohm + wM2 / (r2_ohm + rl_ohm);
      Object.assign(results, { eta_at_rl_pct: r(eta * 100, 2), zin_at_resonance_ohm: r(zin, 3) });
      const ratio = rl_ohm / rlOpt;
      if (ratio > 2 || ratio < 0.5) notes.push(`負載 ${rl_ohm} Ω 偏離最佳負載 ${rlOpt.toFixed(2)} Ω 超過 2 倍，效率約 ${(eta * 100).toFixed(1)}%（上限 ${(etaMax * 100).toFixed(1)}%）；可考慮阻抗匹配或調整 DC-DC 工作點。`);
      if (v_in_rms !== null && v_in_rms !== undefined) {
        requirePositive({ v_in_rms });
        const pIn = (v_in_rms ** 2) / zin;
        Object.assign(results, { p_in_w: r(pIn, 3), p_out_w: r(pIn * eta, 3), i1_rms_a: r(v_in_rms / zin, 4) });
      }
    }
    if (target_efficiency !== null && target_efficiency !== undefined) {
      if (!(target_efficiency > 0 && target_efficiency < 1)) throw new ToolInputError('target_efficiency 請用 0–1 之間的小數（例如 0.85）');
      const s = (1 + target_efficiency) / (1 - target_efficiency);
      const kReq = Math.sqrt(s * s - 1) / Math.sqrt(q1 * q2);
      results.k_required_for_target = r(kReq, 4);
      const pct = (target_efficiency * 100).toFixed(0);
      if (kReq >= 1) notes.push(`在目前 Q 值下，即使 k→1 也無法達到 ${pct}% 效率，需提高線圈 Q 值。`);
      else if (k < kReq * (1 - 1e-9)) notes.push(`要達到 ${pct}% 效率，k 需提升到約 ${kReq.toFixed(3)}（或提高 Q1·Q2）。`);
      else notes.push(`目前 k=${k} 已高於達到 ${pct}% 效率所需的 ${kReq.toFixed(3)}。`);
    }
    const rls = logGrid(rlOpt / 20, rlOpt * 20, 24);
    const etaCurve = rls.map((x) => etaRL(wM2, r1_ohm, r2_ohm, x) * 100);
    const ks = logGrid(0.01, 0.9, 24);
    const etaK = ks.map((kk) => etaMaxFromFom2(kk * kk * q1 * q2) * 100);
    return {
      tool: 'wireless_power_link',
      inputs: { l1_uh, l2_uh, k, f_khz, q1: r(q1, 2), q2: r(q2, 2), rl_ohm, v_in_rms, target_efficiency },
      results, interpretation: notes,
      assumptions: ['串聯–串聯（SS）補償、操作於共振頻率、正弦穩態；R1/R2 應使用操作頻率下的交流電阻（含集膚/鄰近效應）。', '未包含整流器、DC-DC、鐵氧體與金屬異物損耗；實際系統效率會低於此上限。'],
      references: ['06_wireless_charging'],
      charts: [
        makeChart('效率 vs 負載電阻', rls, [{ name: 'η(RL) %', y: etaCurve }], '負載 RL (Ω)', '效率 (%)', true, { ref_lines_x: [{ x: r(rlOpt, 4), label: 'RL,opt' }], marker: { x: r(rlRef, 4) } }),
        makeChart('最大效率 vs 耦合係數 k', ks, [{ name: 'η_max %', y: etaK }], '耦合係數 k', '最大效率 (%)', true, { marker: { x: k } }),
      ],
    };
  }

  // ------------------------------------------------------------ measurement
  const DEFAULT_MASK = [{ f_lo: 100, f_hi: 200, upper_db: 4, lower_db: 4 }, { f_lo: 200, f_hi: 5000, upper_db: 3, lower_db: 3 }, { f_lo: 5000, f_hi: 10000, upper_db: 5, lower_db: 5 }];
  function interpLog(freqs, values, f) {
    if (f <= freqs[0]) return values[0];
    if (f >= freqs[freqs.length - 1]) return values[values.length - 1];
    let lo = 0; let hi = freqs.length - 1;
    while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (freqs[mid] <= f) lo = mid; else hi = mid; }
    const t = (Math.log(f) - Math.log(freqs[lo])) / (Math.log(freqs[hi]) - Math.log(freqs[lo]));
    return values[lo] + t * (values[hi] - values[lo]);
  }
  function bandFor(f, mask) {
    for (let i = 0; i < mask.length; i++) { const b = mask[i]; const last = i === mask.length - 1; if ((b.f_lo <= f && f < b.f_hi) || (last && f === b.f_hi)) return b; }
    return null;
  }
  const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;
  function sampleStd(xs) { if (xs.length < 2) return 0; const m = mean(xs); return Math.sqrt(xs.reduce((a, x) => a + (x - m) ** 2, 0) / (xs.length - 1)); }
  function median(xs) { const s = xs.slice().sort((a, b) => a - b); const n = s.length; return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2; }
  function diagnose(failPoints, sensFail) {
    const h = [];
    if (failPoints.some((p) => p.f < 300 && p.dev < 0)) h.push('低頻不足（<300 Hz）：常見原因為洩漏/密封不良、治具氣密或耳塞配戴，建議檢查組裝氣密與洩壓孔。');
    if (failPoints.some((p) => p.f < 300 && p.dev > 0)) h.push('低頻過多：可能是洩壓孔/調音孔堵塞或阻尼不足。');
    if (failPoints.some((p) => p.f >= 1000 && p.f <= 6000)) h.push('中高頻峰谷偏移（1–6 kHz）：可能與前腔/導管尺寸、阻尼網或單體組裝位置差異有關。');
    if (failPoints.some((p) => p.f > 6000 && p.dev < 0)) h.push('高頻衰減（>6 kHz）：可能防塵網/阻尼網堵塞或點膠過多。');
    if (sensFail) h.push('整體靈敏度超出範圍：可能是單體磁路/音圈差異或驅動電路增益問題。');
    return h;
  }

  function fr_limit_check({ freqs, units, target = null, upper = null, lower = null, mask = null, normalize_at_hz = 1000, sensitivity_tolerance_db = 3 }) {
    const n = freqs.length;
    if (n < 5) throw new ToolInputError('頻率點數太少（至少需要 5 點）');
    for (let i = 0; i < n; i++) if (freqs[i] <= 0 || (i < n - 1 && freqs[i + 1] <= freqs[i])) throw new ToolInputError('頻率欄位必須為遞增的正數');
    const names = Object.keys(units);
    if (!names.length) throw new ToolInputError('找不到量測資料欄位');
    for (const nm of names) {
      if (units[nm].length !== n) throw new ToolInputError(`欄位 ${nm} 的長度與頻率欄位不一致`);
      if (units[nm].some((v) => !isFinite(v))) throw new ToolInputError(`欄位 ${nm} 含有非數值資料`);
    }
    const absolute = upper !== null && lower !== null;
    let ref; let refSource;
    if (absolute) { ref = target !== null ? target : upper.map((u, i) => (u + lower[i]) / 2); refSource = target !== null ? 'target' : 'limit_midline'; }
    else if (target !== null) { ref = target.slice(); refSource = 'target'; }
    else if (names.length >= 3) { ref = freqs.map((_, i) => median(names.map((nm) => units[nm][i]))); refSource = 'batch_median'; }
    else throw new ToolInputError('少於 3 組樣品時請提供 target 欄位（或 upper/lower 限制線）');
    mask = mask || DEFAULT_MASK;
    const doNorm = !absolute && normalize_at_hz !== null && normalize_at_hz !== undefined;
    const refAtNorm = normalize_at_hz ? interpLog(freqs, ref, normalize_at_hz) : null;
    const checked = [];
    for (let i = 0; i < n; i++) {
      if (absolute) checked.push([i, upper[i], lower[i]]);
      else { const b = bandFor(freqs[i], mask); if (b) checked.push([i, ref[i] + b.upper_db, ref[i] - b.lower_db]); }
    }
    const unitRows = []; const normCurves = {}; const devsBy = {}; const failCount = new Array(n).fill(0); const sensValues = [];
    for (const nm of names) {
      const ys = units[nm]; let offset = 0; let sens = null; let sensPass = true;
      if (normalize_at_hz !== null && normalize_at_hz !== undefined) {
        sens = interpLog(freqs, ys, normalize_at_hz); sensValues.push(sens);
        if (!absolute && refAtNorm !== null) sensPass = Math.abs(sens - refAtNorm) <= sensitivity_tolerance_db;
        if (doNorm) offset = refAtNorm - sens;
      }
      const yn = ys.map((v) => v + offset); normCurves[nm] = yn;
      const devs = yn.map((v, i) => v - ref[i]); devsBy[nm] = devs;
      const failPoints = []; let worst = null;
      for (const [i, up, lo] of checked) {
        if (worst === null || Math.abs(devs[i]) > Math.abs(worst[1])) worst = [freqs[i], devs[i]];
        if (yn[i] - up > 0 || lo - yn[i] > 0) { failPoints.push({ i, f: freqs[i], dev: devs[i] }); failCount[i] += 1; }
      }
      const ranges = [];
      for (const p of failPoints) {
        const last = ranges[ranges.length - 1];
        if (last && p.i === last._last + 1) { last._last = p.i; last.f_end_hz = p.f; if (Math.abs(p.dev) > Math.abs(last.worst_dev_db)) last.worst_dev_db = p.dev; }
        else ranges.push({ _last: p.i, f_start_hz: p.f, f_end_hz: p.f, worst_dev_db: p.dev });
      }
      const outRanges = ranges.map((rg) => ({ f_start_hz: r(rg.f_start_hz, 1), f_end_hz: r(rg.f_end_hz, 1), worst_dev_db: r(rg.worst_dev_db, 2) }));
      const passed = !failPoints.length && sensPass;
      unitRows.push({ unit: nm, pass: passed, sensitivity_db: r(sens, 2), sensitivity_pass: sensPass, max_abs_dev_db: worst ? r(Math.abs(worst[1]), 2) : null, worst_freq_hz: worst ? r(worst[0], 1) : null, fail_ranges: outRanges, diagnosis: passed ? [] : diagnose(failPoints, !sensPass) });
    }
    const nPass = unitRows.filter((u) => u.pass).length;
    const yieldPct = (100 * nPass) / unitRows.length;
    let batch = null; let meanDev = null; let stdDev = null;
    if (names.length >= 2) {
      meanDev = freqs.map((_, i) => mean(names.map((nm) => devsBy[nm][i])));
      stdDev = freqs.map((_, i) => sampleStd(names.map((nm) => devsBy[nm][i])));
      let sensStats = null;
      if (sensValues.length && !absolute && refAtNorm !== null) {
        const mu = mean(sensValues); const sd = sampleStd(sensValues);
        const usl = refAtNorm + sensitivity_tolerance_db; const lsl = refAtNorm - sensitivity_tolerance_db;
        const cpk = sd > 0 ? Math.min(usl - mu, mu - lsl) / (3 * sd) : null;
        sensStats = { mean_db: r(mu, 2), std_db: r(sd, 3), usl_db: r(usl, 2), lsl_db: r(lsl, 2), cpk: r(cpk, 2) };
      }
      let worstIdx = 0; for (let i = 1; i < n; i++) if (failCount[i] > failCount[worstIdx]) worstIdx = i;
      let stdIdx = 0; for (let i = 1; i < n; i++) if (stdDev[i] > stdDev[stdIdx]) stdIdx = i;
      batch = { n_units: names.length, n_pass: nPass, yield_pct: r(yieldPct, 1), max_std_db: r(stdDev[stdIdx], 3), max_std_freq_hz: r(freqs[stdIdx], 1), most_failed_freq_hz: failCount[worstIdx] >= 2 ? r(freqs[worstIdx], 1) : null, max_fails_at_one_freq: failCount[worstIdx], sensitivity: sensStats, fail_count_per_freq: failCount };
    }
    const upLine = new Array(n).fill(null); const loLine = new Array(n).fill(null);
    for (const [i, up, lo] of checked) { upLine[i] = up; loLine[i] = lo; }
    const series = [{ name: refSource !== 'batch_median' ? '參考曲線' : '參考曲線（批次中位數）', y: ref, style: 'reference' }, { name: '上限', y: upLine, style: 'limit' }, { name: '下限', y: loLine, style: 'limit' }];
    for (const row of unitRows.slice(0, 30)) series.push({ name: row.unit, y: normCurves[row.unit], style: row.pass ? 'unit_pass' : 'unit_fail' });
    const charts = [makeChart('頻率響應與 limit mask' + (doNorm ? `（已於 ${normalize_at_hz} Hz 正規化）` : ''), freqs, series, '頻率 (Hz)', 'SPL (dB)')];
    if (batch) {
      const meanAbs = ref.map((v, i) => v + meanDev[i]);
      charts.push(makeChart('批次統計：平均 ± 3σ 包絡', freqs, [{ name: '平均', y: meanAbs, style: 'reference' }, { name: '+3σ', y: meanAbs.map((v, i) => v + 3 * stdDev[i]), style: 'limit' }, { name: '-3σ', y: meanAbs.map((v, i) => v - 3 * stdDev[i]), style: 'limit' }], '頻率 (Hz)', 'SPL (dB)'));
    }
    const notes = [];
    if (batch) {
      notes.push(`良率 ${yieldPct.toFixed(1)}%（${nPass}/${unitRows.length}）。`);
      if (batch.sensitivity && batch.sensitivity.cpk !== null) { const cpk = batch.sensitivity.cpk; const level = cpk >= 1.33 ? '製程能力充足' : cpk >= 1 ? '勉強可接受' : '製程能力不足'; notes.push(`靈敏度 Cpk ≈ ${cpk.toFixed(2)}（${level}；常見要求 ≥ 1.33）。`); }
      if (batch.most_failed_freq_hz) notes.push(`最常超標的頻點約 ${batch.most_failed_freq_hz} Hz（${batch.max_fails_at_one_freq} 顆在此超標）。`);
      else if (batch.max_fails_at_one_freq === 1) notes.push('各頻點最多只有 1 顆超標，沒有共同的失效頻段；請看各顆的失效頻段與可能原因。');
    } else notes.push(unitRows[0].pass ? 'PASS' : 'FAIL');
    return {
      tool: 'fr_limit_check',
      inputs: { n_points: n, n_units: names.length, reference: refSource, mode: absolute ? 'absolute_limits' : 'relative_mask', normalize_at_hz: doNorm ? normalize_at_hz : null, mask: absolute ? null : mask, sensitivity_tolerance_db },
      results: { units: unitRows, batch, yield_pct: r(yieldPct, 1) },
      interpretation: notes,
      assumptions: ['診斷建議為常見推測方向，需搭配拆解、重測或交叉驗證確認。', '批次中位數僅適合作為示範參考；實務上應使用 golden sample 或設計目標曲線。'],
      references: ['05_production_test', '04_acoustic_measurement'],
      charts,
    };
  }

  // ----------------------------------------------------------------- signal
  function fftInPlace(re, im) {
    const n = re.length;
    for (let i = 1, j = 0; i < n; i++) {
      let bit = n >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
    }
    for (let len = 2; len <= n; len <<= 1) {
      const ang = (-2 * Math.PI) / len; const half = len >> 1;
      for (let i = 0; i < n; i += len) {
        for (let k = 0; k < half; k++) {
          const wr = Math.cos(ang * k); const wi = Math.sin(ang * k);
          const a = i + k; const b = a + half;
          const xr = re[b] * wr - im[b] * wi; const xi = re[b] * wi + im[b] * wr;
          re[b] = re[a] - xr; im[b] = im[a] - xi; re[a] += xr; im[a] += xi;
        }
      }
    }
  }
  // 4-term Blackman-Harris window, +-6 bins per spectral line (see app/tools/signal.py)
  const BAND = 6; const BH4 = [0.35875, 0.48829, 0.14128, 0.01168]; const SNR_RELIABLE_DB = 80;
  function bandBins(kc, nyq) { const out = []; for (let k = Math.max(1, kc - BAND); k <= Math.min(nyq, kc + BAND); k++) out.push(k); return out; }
  function refine(db, k) { if (k <= 0 || k >= db.length - 1) return k; const a = db[k - 1]; const b = db[k]; const c = db[k + 1]; const den = a - 2 * b + c; return den === 0 ? k : k + (0.5 * (a - c)) / den; }
  const sig6 = (x) => Number(Number(x).toPrecision(6));

  function analyze_signal({ values, fs_hz = null, times = null, n_harmonics = 5, label = 'signal' }) {
    const x = Float64Array.from(values);
    if (x.length < 64) throw new ToolInputError('樣本數太少（至少 64 點）');
    if (x.some((v) => !isFinite(v))) throw new ToolInputError('訊號含有非數值資料');
    const notes = [];
    if (fs_hz === null || fs_hz === undefined) {
      if (!times || times.length !== x.length) throw new ToolInputError('請提供取樣率 fs_hz，或提供時間欄位');
      const dt = (times[times.length - 1] - times[0]) / (times.length - 1);
      let bad = false; let maxDev = 0;
      for (let i = 1; i < times.length; i++) { const d = times[i] - times[i - 1]; if (d <= 0) bad = true; maxDev = Math.max(maxDev, Math.abs(d - dt)); }
      if (dt <= 0 || bad) throw new ToolInputError('時間欄位必須嚴格遞增');
      fs_hz = 1 / dt;
      if (maxDev > 0.01 * dt) notes.push('時間間隔不均勻（>1%），FFT 結果可能失真，建議先重新取樣。');
    }
    if (!(fs_hz > 0)) throw new ToolInputError('取樣率必須大於 0');
    const dc = mean(Array.from(x));
    const ac = x.map((v) => v - dc);
    let ss = 0; let peak = 0; for (const v of ac) { ss += v * v; peak = Math.max(peak, Math.abs(v)); }
    const rms = Math.sqrt(ss / ac.length); const crest = rms > 0 ? peak / rms : null;
    const nFft = 1 << Math.floor(Math.log2(Math.min(x.length, 65536)));
    const re = new Float64Array(nFft); const im = new Float64Array(nFft);
    let wsum = 0;
    for (let i = 0; i < nFft; i++) { const t = (2 * Math.PI * i) / (nFft - 1); const w = BH4[0] - BH4[1] * Math.cos(t) + BH4[2] * Math.cos(2 * t) - BH4[3] * Math.cos(3 * t); wsum += w; re[i] = ac[i] * w; }
    fftInPlace(re, im);
    const nb = nFft / 2 + 1;
    const mag = new Float64Array(nb); const power = new Float64Array(nb); const amp = new Float64Array(nb); const db = new Float64Array(nb);
    for (let k = 0; k < nb; k++) { mag[k] = Math.hypot(re[k], im[k]); power[k] = mag[k] * mag[k]; amp[k] = (2 * mag[k]) / wsum; }
    amp[0] = mag[0] / wsum;
    for (let k = 0; k < nb; k++) db[k] = 20 * Math.log10(Math.max(amp[k], 1e-15));
    const df = fs_hz / nFft; const nyq = nb - 1;
    let k1 = 1; for (let k = 2; k < nb; k++) if (amp[k] > amp[k1]) k1 = k;
    const k1Ref = refine(db, k1); const f1 = k1Ref * df;
    const used = new Set(bandBins(k1, nyq));
    let e1 = 0; for (const k of [...used].sort((a, b) => a - b)) e1 += power[k];
    const harmonics = []; let eHarm = 0;
    for (let h = 2; h <= n_harmonics; h++) {
      const kc = pyRound(h * k1Ref);
      if (kc + BAND > nyq) break;
      const lo = Math.max(1, kc - 2); const hi = Math.min(nyq, kc + 2);
      let kh = lo; for (let k = lo + 1; k <= hi; k++) if (amp[k] > amp[kh]) kh = k;
      const own = bandBins(kh, nyq).filter((k) => !used.has(k));
      let eh = 0; for (const k of own) eh += power[k];
      eHarm += eh; for (const k of own) used.add(k);
      harmonics.push({ order: h, frequency_hz: r(kh * df, 2), level_dbc: r(10 * Math.log10(Math.max(eh, 1e-30) / e1), 2) });
    }
    // Noise = bins outside the lines and the DC/drift region, rescaled to cover the bins under the lines
    const dcBins = []; for (let k = 1; k <= BAND; k++) if (!used.has(k)) dcBins.push(k);
    const dcSet = new Set(dcBins);
    let eRest = 0; let nRest = 0;
    for (let k = 1; k <= nyq; k++) if (!used.has(k) && !dcSet.has(k)) { eRest += power[k]; nRest++; }
    const nNoiseBand = nyq - dcBins.length;
    const eNoise = nRest > 0 ? Math.max((eRest * nNoiseBand) / nRest, 1e-30) : 1e-30;
    const thd = e1 > 0 ? Math.sqrt(eHarm / e1) : null;
    const thdN = e1 > 0 ? Math.sqrt((eHarm + eNoise) / e1) : null;
    const snr = e1 > 0 ? 10 * Math.log10(e1 / eNoise) : null;
    const peaks = [];
    for (let k = 1; k < nyq; k++) if (amp[k] > amp[k - 1] && amp[k] >= amp[k + 1]) peaks.push(k);
    peaks.sort((a, b) => (amp[b] - amp[a]) || (a - b));
    const top = peaks.slice(0, 5).map((k) => ({ frequency_hz: r(refine(db, k) * df, 2), amplitude: sig6(amp[k]), level_db_re_fund: r(db[k] - db[k1], 2) }));
    const group = Math.max(1, Math.ceil(nb / 1024)); const fx = []; const fy = [];
    for (let start = 1; start < nb; start += group) {
      const stop = Math.min(nb, start + group); let j = start;
      for (let k = start + 1; k < stop; k++) if (db[k] - db[k1] > db[j] - db[k1]) j = k;
      fx.push(j * df); fy.push(Math.max(db[j] - db[k1], -160));
    }
    const nWave = Math.min(x.length, 1000); const tx = []; for (let i = 0; i < nWave; i++) tx.push((i / fs_hz) * 1000);
    if (thd !== null) {
      if (thd * 100 > 10) notes.push(`THD ≈ ${(thd * 100).toFixed(2)}%，失真明顯；若為振動訊號可能表示非線性、鬆動或撞擊。`);
      else if (thd * 100 > 1) notes.push(`THD ≈ ${(thd * 100).toFixed(2)}%，有可觀測的諧波成分。`);
      else notes.push(`THD ≈ ${(thd * 100).toFixed(3)}%，接近純音。`);
    }
    if (snr !== null && snr > SNR_RELIABLE_DB) notes.push(`SNR 超過約 ${SNR_RELIABLE_DB} dB，已接近 FFT 視窗的洩漏底限（約 89 dB），實際值可能更高；高品質音訊的 SNR／THD+N 應以音訊分析儀確認。`);
    if (k1 < 2 * BAND + 1) notes.push('基頻在頻譜上距離 DC 太近（頻率解析度不足），諧波與基頻的能量可能重疊；建議增加取樣點數或提高訊號頻率。');
    if (f1 > 0.45 * fs_hz) notes.push('主頻接近 Nyquist 頻率，請確認是否有混疊（aliasing）。');
    return {
      tool: 'analyze_signal',
      inputs: { label, n_samples: x.length, fs_hz: r(fs_hz, 2), n_fft: nFft, window: 'blackman-harris-4', n_harmonics },
      results: { dc_offset: sig6(dc), rms_ac: sig6(rms), peak_ac: sig6(peak), crest_factor: r(crest, 3), frequency_resolution_hz: r(df, 4), fundamental_hz: r(f1, 2), fundamental_amplitude: sig6(amp[k1]), thd_pct: r(thd !== null ? thd * 100 : null, 4), thd_n_pct: r(thdN !== null ? thdN * 100 : null, 4), snr_db: r(snr, 2), harmonics, top_peaks: top },
      interpretation: notes,
      assumptions: ['使用 4 項 Blackman–Harris 窗（旁瓣 −92 dB）與 2 的次方長度 FFT；每條譜線以 ±6 bins 積分能量。', 'THD = √(ΣP_harmonics / P_fundamental)；雜訊為扣除基頻、諧波與 DC 附近 bins 後的剩餘能量，被譜線遮住的 bins 以平均雜訊密度補回。', 'THD+N = √((ΣP_harmonics + P_noise) / P_fundamental)；SNR = 10·log10(P_fundamental / P_noise)。', '非整數週期訊號的量測底限約 89 dB；SNR 在 80 dB 以內誤差小於 1 dB。'],
      references: ['07_sensor_signal_analysis'],
      charts: [makeChart('頻譜（相對基頻 dB）', fx, [{ name: '頻譜', y: fy }], '頻率 (Hz)', 'dB re 基頻', false), makeChart(`時域波形（前 ${nWave} 點）`, tx, [{ name: label, y: Array.from(x.slice(0, nWave)) }], '時間 (ms)', '數值', false)],
    };
  }

  // ------------------------------------------------------------- design DRC
  const QI_RANGES = { qi_v1: [110, 205, 'Qi v1.x（BPP/EPP）常見操作頻率約 110–205 kHz'], qi2_mpp: [360, 360, 'Qi2 MPP 固定操作於 360 kHz'] };
  const finding = (id, severity, title, detail, value = null, limit = null, reference = '') => ({ id, severity, title, detail, value, limit, reference });
  const pick = (obj, keys) => { const o = {}; for (const k of keys) if (obj[k] !== undefined && obj[k] !== null) o[k] = obj[k]; return o; };

  function design_review(specIn) {
    const spec = Object.assign({}, specIn || {}); const kind = spec.type; delete spec.type;
    const findings = []; const missing = []; const recs = []; let calc;
    if (kind === 'closed_box') {
      const targetF3 = spec.target_f3_hz ?? null;
      calc = closed_box_response(pick(spec, ['fs_hz', 'qts', 'vas_l', 'vb_l', 'qes']));
      const res = calc.results; const q = res.qtc;
      if (q > 1.0) {
        findings.push(finding('CB-Q-HIGH', 'warning', 'Qtc 偏高', '低頻有峰值、暫態較差。', q, '≤ 1.0', '01_closed_box'));
        if (spec.qts < 0.707) recs.push(`加大箱體以降低 Qtc；Qtc = 0.707 約需 ${(spec.vas_l / ((0.707 / spec.qts) ** 2 - 1)).toFixed(1)} L。`);
        else recs.push('此單體 Qts ≥ 0.707，密閉箱無法得到平坦響應，建議更換單體或改用其他設計。');
      } else if (q < 0.5) findings.push(finding('CB-Q-LOW', 'info', 'Qtc 偏低（過阻尼）', '暫態佳但低頻提早滾降。', q, '≥ 0.5', '01_closed_box'));
      else findings.push(finding('CB-Q-OK', 'info', 'Qtc 在常見範圍', '0.5–1.0 之間。', q, '0.5–1.0', '01_closed_box'));
      if (res.ebp !== null && res.ebp >= 90) findings.push(finding('CB-EBP', 'warning', 'EBP 偏高', '經驗上較適合低音反射設計（僅供參考）。', res.ebp, '< 90', '01_closed_box'));
      if (res.ebp === null) missing.push('qes（用於計算 EBP，判斷適合密閉或低音反射）');
      if (targetF3 !== null) {
        if (res.f3_hz > targetF3) { findings.push(finding('CB-F3', 'error', 'f3 未達規格', `計算 f3 = ${res.f3_hz} Hz，高於目標 ${targetF3} Hz。`, res.f3_hz, `≤ ${targetF3}`, '01_closed_box')); recs.push('可加大箱體、選用 Fs 更低的單體，或評估低音反射設計。'); }
        else findings.push(finding('CB-F3', 'info', 'f3 符合規格', '', res.f3_hz, `≤ ${targetF3}`, '01_closed_box'));
      } else missing.push('target_f3_hz（低頻延伸規格）');
    } else if (kind === 'vented_box') {
      const targetF3 = spec.target_f3_hz ?? null;
      calc = vented_box_response(pick(spec, ['fs_hz', 'qts', 'vas_l', 'vb_l', 'fb_hz', 'ql', 'port_diameter_mm', 'n_ports', 'qes']));
      const res = calc.results;
      if (res.max_passband_gain_db > 1.0) { findings.push(finding('VB-RIPPLE', 'warning', '通帶有低頻隆起', '響應峰值超過 +1 dB。', res.max_passband_gain_db, '≤ +1 dB', '02_vented_box')); recs.push('降低 fb 或加大箱體可減少隆起。'); }
      const port = res.port;
      if (port === null) missing.push('port_diameter_mm（導管尺寸，用於計算長度）');
      else if (port.physical_length_mm !== null && port.physical_length_mm <= 0) { findings.push(finding('VB-PORT-NEG', 'error', '導管長度不可行', '計算長度 ≤ 0。', port.physical_length_mm, '> 0', '02_vented_box')); recs.push('縮小導管直徑或降低調諧頻率。'); }
      if (spec.qes) { const ebp = spec.fs_hz / spec.qes; if (ebp <= 50) findings.push(finding('VB-EBP', 'warning', 'EBP 偏低', '經驗上較適合密閉箱（僅供參考）。', r(ebp, 1), '> 50', '02_vented_box')); }
      if (targetF3 !== null && res.f3_hz !== null) { const ok = res.f3_hz <= targetF3; findings.push(finding('VB-F3', ok ? 'info' : 'error', ok ? 'f3 符合規格' : 'f3 未達規格', '', res.f3_hz, `≤ ${targetF3}`, '02_vented_box')); }
      for (const txt of calc.interpretation) if (txt.includes('長度接近或超過')) findings.push(finding('VB-PORT-FIT', 'warning', '導管可能放不進箱體', txt, port ? port.physical_length_mm : null, null, '02_vented_box'));
    } else if (kind === 'wpt') {
      const standard = spec.standard ?? null;
      calc = wireless_power_link(pick(spec, ['l1_uh', 'l2_uh', 'k', 'f_khz', 'q1', 'q2', 'r1_ohm', 'r2_ohm', 'rl_ohm', 'v_in_rms', 'target_efficiency']));
      const res = calc.results; const target = spec.target_efficiency ?? null;
      if (target !== null) {
        if (res.eta_max_pct < target * 100) { findings.push(finding('WPT-ETA', 'error', '效率上限低於目標', `η_max = ${res.eta_max_pct}%，需 k ≥ ${res.k_required_for_target}。`, res.eta_max_pct, `≥ ${(target * 100).toFixed(0)}%`, '06_wireless_charging')); recs.push('改善對位/縮短距離以提高 k，或改用 Litz 線、鐵氧體以提高 Q 值。'); }
        else findings.push(finding('WPT-ETA', 'info', '效率上限達標', '', res.eta_max_pct, `≥ ${(target * 100).toFixed(0)}%`, '06_wireless_charging'));
      } else missing.push('target_efficiency（效率目標）');
      if ('eta_at_rl_pct' in res) { const ratio = spec.rl_ohm / res.rl_opt_ohm; if (ratio > 2 || ratio < 0.5) findings.push(finding('WPT-RL', 'warning', '負載偏離最佳值', `RL/RL,opt = ${ratio.toFixed(2)}。`, spec.rl_ohm, `≈ ${res.rl_opt_ohm} Ω`, '06_wireless_charging')); }
      if (standard in QI_RANGES) { const [lo, hi, desc] = QI_RANGES[standard]; const f = spec.f_khz; if (!(lo <= f && f <= hi)) findings.push(finding('WPT-FREQ', 'warning', '操作頻率與標準不符', desc, f, lo !== hi ? `${lo}–${hi} kHz` : `${lo} kHz`, '06_wireless_charging')); }
      if (res.figure_of_merit_kQ < 3) findings.push(finding('WPT-FOM', 'warning', 'k·√(Q1Q2) 偏低', 'FoM < 3 時效率上限通常低於約 50%。', res.figure_of_merit_kQ, '≥ 3', '06_wireless_charging'));
    } else if (kind === 'helmholtz') {
      const tol = spec.diameter_tolerance_pct ?? null; const band = spec.allowed_band_hz ?? null;
      const base = pick(spec, ['volume_cc', 'neck_diameter_mm', 'neck_length_mm', 'n_necks', 'end_condition', 'temp_c', 'target_hz']);
      calc = helmholtz_resonance(base);
      const f = calc.results.resonance_hz;
      if (band) { const [lo, hi] = band; const ok = lo <= f && f <= hi; findings.push(finding('HH-BAND', ok ? 'info' : 'error', ok ? '共振頻率在允許範圍' : '共振頻率超出允許範圍', '', f, `${lo}–${hi} Hz`, '03_helmholtz_vents')); }
      if (tol) {
        const d = spec.neck_diameter_mm; const rest = pick(spec, ['volume_cc', 'neck_length_mm', 'n_necks', 'end_condition', 'temp_c']);
        const fLo = helmholtz_resonance(Object.assign({}, rest, { neck_diameter_mm: d * (1 - tol / 100) })).results.resonance_hz;
        const fHi = helmholtz_resonance(Object.assign({}, rest, { neck_diameter_mm: d * (1 + tol / 100) })).results.resonance_hz;
        const spread = ((fHi - fLo) / f) * 100; const sev = spread > 10 ? 'warning' : 'info';
        findings.push(finding('HH-TOL', sev, '孔徑公差造成的頻率變異', `孔徑 ±${tol}% → 共振 ${fLo}–${fHi} Hz（變異 ${spread.toFixed(1)}%）。`, r(spread, 1), '≤ 10%', '03_helmholtz_vents'));
        if (sev === 'warning') recs.push('收緊孔徑公差，或以阻尼網降低共振峰對公差的敏感度。');
      } else missing.push('diameter_tolerance_pct（孔徑製造公差，用於估計頻率變異）');
      for (const txt of calc.interpretation) if (txt.includes('集總參數假設')) findings.push(finding('HH-LUMPED', 'warning', '集總參數假設可能不成立', txt, null, null, '03_helmholtz_vents'));
    } else throw new ToolInputError('type 必須是 closed_box / vented_box / wpt / helmholtz');
    const sev = new Set(findings.map((f) => f.severity));
    const verdict = sev.has('error') ? 'fail' : sev.has('warning') ? 'warning' : 'pass';
    const nErr = findings.filter((f) => f.severity === 'error').length; const nWarn = findings.filter((f) => f.severity === 'warning').length;
    const summary = { pass: '所有規則通過。', warning: `有 ${nWarn} 項警告需確認。`, fail: `有 ${nErr} 項錯誤、${nWarn} 項警告。` }[verdict];
    return { spec_type: kind, verdict, summary, key_results: calc.results, findings, recommendations: recs, missing_info: missing, references: calc.references, charts: calc.charts || [], narrative: null, narrative_source: 'rules' };
  }

  const TOOLS = { closed_box_response, vented_box_response, helmholtz_resonance, wireless_power_link };

  // --------------------------------------------------------------- CSV I/O
  const FREQ_NAMES = new Set(['freq', 'frequency', 'hz', 'f', 'freq_hz', 'frequency_hz', '頻率']);
  const TIME_NAMES = new Set(['time', 't', 'sec', 'seconds', 'time_s', 't_s', '時間']);
  const SPECIAL = { target: 'target', '目標': 'target', upper: 'upper', '上限': 'upper', lower: 'lower', '下限': 'lower' };
  const isNum = (s) => s !== '' && isFinite(Number(s));

  function readNumericTable(text) {
    if (!text || !text.trim()) throw new ToolInputError('CSV 內容是空的');
    const lines = text.replace(/^﻿/, '').split(/\r?\n/).filter((l) => l.trim() && !l.trim().startsWith('#'));
    const counts = [[',', (lines[0].match(/,/g) || []).length], ['\t', (lines[0].match(/\t/g) || []).length], [';', (lines[0].match(/;/g) || []).length]];
    counts.sort((a, b) => b[1] - a[1]);
    const delim = counts[0][1] > 0 ? counts[0][0] : /\s+/;
    const split = (l) => l.trim().split(delim).map((c) => c.trim());
    let header = split(lines[0]); let start = 1;
    if (header.every(isNum)) { header = header.map((_, i) => `col${i}`); start = 0; }
    const cols = header.map(() => []);
    for (let i = start; i < lines.length; i++) { const cells = split(lines[i]); header.forEach((_, j) => cols[j].push(isNum(cells[j] ?? '') ? Number(cells[j]) : NaN)); }
    const keep = header.map((_, j) => cols[j].some((v) => !isNaN(v)));
    const names = header.filter((_, j) => keep[j]); const data = cols.filter((_, j) => keep[j]);
    const nRows = data.length ? data[0].length : 0; const rows = [];
    for (let i = 0; i < nRows; i++) if (data.every((c) => !isNaN(c[i]))) rows.push(i);
    const table = {}; names.forEach((nm, j) => { table[nm] = rows.map((i) => data[j][i]); });
    if (!names.length || !rows.length) throw new ToolInputError('CSV 中沒有數值資料');
    return { names, table };
  }

  function parseFrCsv(text) {
    const { names, table } = readNumericTable(text);
    if (names.length < 2) throw new ToolInputError('頻響 CSV 至少需要「頻率」與一個量測欄位');
    const fcol = names.find((c) => FREQ_NAMES.has(c.toLowerCase())) || names[0];
    const order = table[fcol].map((v, i) => [v, i]).sort((a, b) => a[0] - b[0] || a[1] - b[1]).map((p) => p[1]);
    const freqs = order.map((i) => table[fcol][i]);
    const special = { target: null, upper: null, lower: null }; const units = {};
    for (const c of names) {
      if (c === fcol) continue;
      const vals = order.map((i) => table[c][i]); const key = SPECIAL[c.toLowerCase()];
      if (key) special[key] = vals; else units[c] = vals;
    }
    if (!Object.keys(units).length) throw new ToolInputError('找不到量測欄位（target/upper/lower 以外的欄位）');
    return { freqs, units, special };
  }

  function parseSignalCsv(text, column = null) {
    const { names, table } = readNumericTable(text);
    let tcol = names.find((c) => TIME_NAMES.has(c.toLowerCase())) || null;
    if (tcol === null && names.length >= 2) {
      const first = table[names[0]];
      const mono = first.every((v, i) => i === 0 || v >= first[i - 1]);
      if (mono && !/^(col0|index|idx|n)$/.test(names[0].toLowerCase())) {
        const diffs = first.slice(1).map((v, i) => v - first[i]);
        if (diffs.length && diffs.every((d) => d > 0) && sampleStd(diffs) <= 0.01 * mean(diffs)) tcol = names[0];
      }
    }
    const valueCols = names.filter((c) => c !== tcol);
    let vcol = valueCols[0];
    if (column) { if (!valueCols.includes(column)) throw new ToolInputError(`找不到欄位 ${column}（可用欄位：${valueCols.join(', ')}）`); vcol = column; }
    return { times: tcol ? table[tcol] : null, values: table[vcol], label: vcol };
  }

  // ------------------------------------------------------------- retrieval
  const CJK = '㐀-䶿一-鿿豈-﫿';
  const TOKEN_RE = new RegExp('[a-z0-9]+(?:\\.[0-9]+)?|[' + CJK + ']+', 'g');
  const CJK_CHAR = new RegExp('[' + CJK + ']');
  const normalize = (t) => (t || '').normalize('NFKC').toLowerCase();

  class Engine {
    constructor(lexicon, chunks) {
      this.lex = lexicon; this.stop = new Set(lexicon.stopwords);
      this.setChunks(chunks || []);
      const rt = lexicon.router; const num = rt.number;
      this.params = {};
      for (const [name, spec] of Object.entries(rt.params)) this.params[name] = { patterns: spec.patterns.map((p) => new RegExp(p.split('NUM').join(num))), units: spec.units, factors: spec.pattern_factors || null };
      this.rt = rt;
    }
    tokenize(text, stop = this.stop) {
      const out = []; const t = normalize(text); TOKEN_RE.lastIndex = 0; let m;
      while ((m = TOKEN_RE.exec(t)) !== null) {
        const s = m[0];
        if (CJK_CHAR.test(s[0])) { if (s.length === 1) out.push(s); else for (let i = 0; i < s.length - 1; i++) out.push(s.slice(i, i + 2)); }
        else out.push(s);
      }
      return out.filter((x) => !stop.has(x));
    }
    variantInQuery(variant, qnorm, qtokens) {
      const v = normalize(variant);
      if (/^[\x00-\x7f]+$/.test(v)) { const vt = this.tokenize(v, new Set()); return vt.length > 0 && vt.every((t) => qtokens.has(t)); }
      return qnorm.includes(v);
    }
    expandQuery(query, useSynonyms = true) {
      const weights = new Map();
      for (const t of this.tokenize(query)) if (!weights.has(t)) weights.set(t, 1.0);
      if (useSynonyms) {
        const qnorm = normalize(query); const qtokens = new Set(this.tokenize(query, new Set())); const w = this.lex.synonym_weight;
        for (const group of this.lex.synonyms) {
          if (group.some((v) => this.variantInQuery(v, qnorm, qtokens))) for (const v of group) for (const t of this.tokenize(v)) if (!weights.has(t)) weights.set(t, w);
        }
      }
      return Array.from(weights.entries());
    }
    setChunks(chunks) {
      this.chunks = chunks; this.k1 = 1.5; this.b = 0.75;
      this.tfs = chunks.map((c) => { const m = new Map(); for (const t of this.tokenize(`${c.doc_title} ${c.section}\n${c.text}`)) m.set(t, (m.get(t) || 0) + 1); return m; });
      this.titleTokens = chunks.map((c) => new Set(this.tokenize(c.doc_title)));
      this.lens = this.tfs.map((m) => { let s = 0; for (const v of m.values()) s += v; return s; });
      const n = chunks.length; this.avgdl = n ? this.lens.reduce((a, b) => a + b, 0) / n : 0;
      const df = new Map(); for (const m of this.tfs) for (const t of m.keys()) df.set(t, (df.get(t) || 0) + 1);
      this.idf = new Map(); for (const [t, d] of df) this.idf.set(t, Math.log(1 + (n - d + 0.5) / (d + 0.5)));
    }
    search(query, k = 5, useSynonyms = true) {
      const weighted = this.expandQuery(query, useSynonyms); const n = this.chunks.length; const scores = new Array(n).fill(0);
      for (const [term, w] of weighted) {
        const idf = this.idf.get(term); if (idf === undefined) continue;
        for (let i = 0; i < n; i++) { const f = this.tfs[i].get(term); if (f) scores[i] += (w * idf * f * (this.k1 + 1)) / (f + this.k1 * (1 - this.b + (this.b * this.lens[i]) / this.avgdl)); }
      }
      let order = scores.map((s, i) => i).filter((i) => scores[i] > 0).sort((a, b) => (scores[b] - scores[a]) || (a - b));
      const bmPos = new Map(order.map((idx, j) => [idx, j + 1]));
      // identifier boost (project codes such as "x1" found in a document title) – same rule as Python
      const idents = new Set(this.tokenize(query).filter((t) => /^[a-z][a-z0-9.]*[0-9][a-z0-9.]*$/.test(t)));
      const boosted = new Set();
      if (idents.size) {
        for (const i of order) for (const t of this.titleTokens[i]) if (idents.has(t)) { boosted.add(i); break; }
        order = order.filter((i) => boosted.has(i)).concat(order.filter((i) => !boosted.has(i)));
      }
      return order.slice(0, k).map((idx, j) => { const c = this.chunks[idx]; return { rank: j + 1, chunk_id: c.chunk_id, doc_id: c.doc_id, doc_title: c.doc_title, section: c.section, text: c.text, score: Math.round(scores[idx] * 1e6) / 1e6, scores: { bm25: Math.round(scores[idx] * 1e4) / 1e4, dense: null, rrf: null }, ranks: { bm25: bmPos.get(idx), dense: null }, boosted: boosted.has(idx) }; });
    }

    // -------------------------------------------------------- offline router
    extract(text) {
      const t = normalize(text); const out = {};
      for (const [name, spec] of Object.entries(this.params)) {
        for (let pi = 0; pi < spec.patterns.length; pi++) {
          const m = spec.patterns[pi].exec(t); if (!m) continue;
          const unit = m[2] || '';
          const factor = unit in spec.units ? spec.units[unit] : (spec.units[''] !== undefined ? spec.units[''] : 1);
          const pf = spec.factors ? spec.factors[pi] : 1;
          out[name] = Number((Number(m[1]) * factor * pf).toPrecision(12));
          break;
        }
      }
      return out;
    }
    containsKw(text, kw) {
      const k = normalize(kw);
      if (/^[\x00-\x7f]+$/.test(k)) { const esc = k.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'); return new RegExp('(?<![a-z0-9])' + esc + '(?![a-z0-9])').test(text); }
      return text.includes(k);
    }
    route(text) {
      const t = normalize(text); const params = this.extract(text); const rt = this.rt;
      const kwHits = {}; for (const [intent, kws] of Object.entries(rt.keywords)) kwHits[intent] = kws.some((k) => this.containsKw(t, k));
      let best = null;
      rt.priority.forEach((tool, pidx) => {
        const spec = rt.tools[tool]; const either = (spec.either || []).flat();
        const relevant = Array.from(new Set([...spec.required, ...(spec.optional || []), ...either]));
        const found = relevant.filter((p) => p in params); const reqFound = spec.required.filter((p) => p in params);
        const kw = !!kwHits[spec.intent];
        if (found.length >= 2 && (kw || reqFound.length >= 3)) {
          const score = 2 * reqFound.length + (found.length - reqFound.length) + (kw ? 1.5 : 0);
          if (best === null || score > best[0] || (score === best[0] && -pidx > best[1])) best = [score, -pidx, tool];
        }
      });
      if (best === null) return { intent: 'rag', tool: null, arguments: {}, missing: [], params };
      const tool = best[2]; const spec = rt.tools[tool]; const map = spec.map || {}; const either = (spec.either || []).flat();
      const relevant = Array.from(new Set([...spec.required, ...(spec.optional || []), ...either]));
      const args = {}; for (const p of relevant) if (p in params) args[map[p] || p] = params[p];
      const missing = spec.required.filter((p) => !(p in params));
      for (const grp of spec.either || []) if (!grp.some((x) => x in params)) missing.push(grp[0]);
      return { intent: spec.intent, tool, arguments: args, missing, params };
    }
    splitSentences(text) {
      const out = [];
      for (let line of text.split('\n')) {
        line = line.replace(/^\s*(?:[-*•]|\d+\.)\s+/, '').trim(); if (!line) continue;
        const re = /[^。！？\n]+[。！？]?/g; let m;
        while ((m = re.exec(line)) !== null) { const s = m[0].trim(); if (s.length >= 6) out.push(s); }
      }
      return out;
    }
    pickSentences(text, weighted, n = 2) {
      const sents = this.splitSentences(text); if (!sents.length) return [];
      const scored = sents.map((s, i) => { const toks = new Set(this.tokenize(s)); let sc = 0; for (const [t, w] of weighted) if (toks.has(t)) sc += w; return [sc, i]; });
      let top = scored.slice().sort((a, b) => (b[0] - a[0]) || (a[1] - b[1])).slice(0, n);
      top = top.filter((x) => x[0] > 0); if (!top.length) top = [scored[0]];
      return top.sort((a, b) => a[1] - b[1]).map((x) => sents[x[1]]);
    }
    composeRag(question, hits, maxHits = 3) {
      if (!hits.length) return '知識庫中找不到相關內容。可以換個說法，或到「知識庫」分頁上傳相關文件。';
      const weighted = this.expandQuery(question, true);
      const lines = ['以下整理自知識庫（離線模式：未使用 LLM，內容為原文擷取，請點選出處查看全文）：', ''];
      hits.slice(0, maxHits).forEach((h, i) => { lines.push(`**${h.section}**（${h.doc_title}）`); for (const s of this.pickSentences(h.text, weighted)) lines.push(`- ${s} [${i + 1}]`); lines.push(''); });
      return lines.join('\n').trim();
    }
    composeTool(tool, result, nCite) {
      const fmt = (v) => (typeof v === 'number' ? String(Number(v.toPrecision(10))) : String(v));
      const get = (obj, path) => path.split('.').reduce((o, p) => (o && typeof o === 'object' && p in o ? o[p] : null), obj);
      const lines = [`**計算結果：${this.rt.tool_names[tool] || tool}**（由 \`${tool}\` 工具以程式計算）`, ''];
      for (const [path, label, unit] of this.rt.result_fields[tool] || []) { const v = get(result.results, path); if (v === null || v === undefined) continue; lines.push(`- ${label}：${fmt(v)}${unit ? ' ' + unit : ''}`); }
      if (result.interpretation && result.interpretation.length) lines.push('', '**解讀**', ...result.interpretation.map((x) => `- ${x}`));
      if (result.assumptions && result.assumptions.length) lines.push('', '**模型假設**', ...result.assumptions.map((x) => `- ${x}`));
      if (nCite) lines.push('', '相關理論請參考知識庫出處 [1]' + (nCite === 1 ? '' : `–[${nCite}]`) + '。');
      return lines.join('\n');
    }
    answerOffline(question, k = 4) {
      const route = this.route(question); const hits = this.search(question, k);
      let toolResult = null; let error = null;
      if (route.tool && !route.missing.length) { try { toolResult = TOOLS[route.tool](route.arguments); } catch (e) { if (e instanceof ToolInputError) error = e.message; else throw e; } }
      const cites = (hs) => hs.map((h, i) => ({ n: i + 1, chunk_id: h.chunk_id, doc_id: h.doc_id, doc_title: h.doc_title, section: h.section, text: h.text }));
      let citations; let answer;
      if (toolResult) {
        const refs = new Set(toolResult.references || []);
        let refHits = hits.filter((h) => refs.has(h.doc_id)).slice(0, 2); if (!refHits.length) refHits = hits.slice(0, 1);
        citations = cites(refHits); answer = this.composeTool(route.tool, toolResult, citations.length);
      } else {
        citations = cites(hits.slice(0, 3)); answer = this.composeRag(question, hits);
        if (route.tool && route.missing.length) {
          const spec = this.rt.tools[route.tool]; const lbl = (p) => this.rt.labels[p] || p;
          const got = Object.entries(route.params).filter(([p]) => spec.required.includes(p) || (spec.optional || []).includes(p)).map(([p, v]) => `${lbl(p)}=${Number(v.toPrecision(10))}`).join('、');
          answer = `看起來你想計算 **${this.rt.tool_names[route.tool]}**，目前已讀到：${got || '（無）'}；還需要：**${route.missing.map(lbl).join('、')}**。\n範例：「${this.rt.examples[route.tool]}」\n\n` + answer;
        } else if (error) answer = `⚠️ 參數有誤：${error}\n\n` + answer;
      }
      return { mode: 'offline', intent: route.intent, tool: route.tool, arguments: route.arguments, missing: route.missing, tool_result: toolResult, answer, citations, retrieval: hits };
    }
  }

  return { Engine, ToolInputError, TOOLS, closed_box_response, vented_box_response, helmholtz_resonance, wireless_power_link, fr_limit_check, analyze_signal, design_review, parseFrCsv, parseSignalCsv, logGrid };
});

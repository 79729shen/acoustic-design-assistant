/* Acoustic Design Assistant – single-page UI (Vue 3 + Chart.js, no build step). */
(function () {
  'use strict';
  const { createApp, markRaw, toRaw } = Vue;
  const CFG = window.ADA_CONFIG || { mode: 'auto' };

  // ================================================================ API layer
  const api = {
    isStatic: false,
    engine: null,
    config: null,
    data: null,
    async init() {
      if (CFG.mode !== 'static') {
        try {
          const r = await fetch('api/config', { cache: 'no-store' });
          if (r.ok) { this.config = await r.json(); return; }
        } catch (e) { /* fall through to static mode */ }
      }
      const data = await fetch('data/index.json').then((r) => { if (!r.ok) throw new Error('無法載入 data/index.json'); return r.json(); });
      this.isStatic = true;
      this.data = data;
      this.engine = new ADAEngine.Engine(data.lexicon, data.chunks);
      this.config = { mode: 'static', provider: null, model: null, knowledge: data.stats, tools: data.tools, version: data.version };
    },
    async post(path, body) {
      const r = await fetch(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
      const j = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(typeof j.detail === 'string' ? j.detail : (j.detail ? JSON.stringify(j.detail) : `HTTP ${r.status}`));
      return j;
    },
    wrap(fn) {
      try { return Promise.resolve(fn()); } catch (e) { return Promise.reject(e); }
    },
    tool(name, args) {
      if (this.isStatic) return this.wrap(() => ADAEngine.TOOLS[name](args));
      return this.post(`api/tools/${name}`, { arguments: args });
    },
    analyzeFR(csvText, normalizeAt) {
      if (this.isStatic) return this.wrap(() => { const p = ADAEngine.parseFrCsv(csvText); return ADAEngine.fr_limit_check({ freqs: p.freqs, units: p.units, target: p.special.target, upper: p.special.upper, lower: p.special.lower, normalize_at_hz: normalizeAt }); });
      return this.post('api/analyze/fr', { csv_text: csvText, normalize_at_hz: normalizeAt });
    },
    analyzeSignal(csvText, fs) {
      if (this.isStatic) return this.wrap(() => { const p = ADAEngine.parseSignalCsv(csvText); return ADAEngine.analyze_signal({ values: p.values, fs_hz: fs || null, times: fs ? null : p.times, label: p.label }); });
      return this.post('api/analyze/signal', { csv_text: csvText, fs_hz: fs || null });
    },
    review(spec, useLlm) {
      if (this.isStatic) return this.wrap(() => ADAEngine.design_review(spec));
      return this.post('api/review', { spec, use_llm: useLlm });
    },
    search(query, mode, synonyms) {
      if (this.isStatic) return this.wrap(() => ({ query, mode: 'bm25', hits: this.engine.search(query, 5, synonyms) }));
      return this.post('api/search', { query, k: 5, mode, synonyms });
    },
    async documents() {
      if (this.isStatic) return { documents: this.data.documents, stats: this.data.stats };
      return fetch('api/documents').then((r) => r.json());
    },
    async document(id) {
      if (this.isStatic) { const d = this.data.documents.find((x) => x.doc_id === id); return Object.assign({}, d, { chunks: this.data.chunks.filter((c) => c.doc_id === id) }); }
      return fetch(`api/documents/${encodeURIComponent(id)}`).then((r) => r.json());
    },
    async upload(file) {
      const fd = new FormData(); fd.append('file', file);
      const r = await fetch('api/documents', { method: 'POST', body: fd });
      const j = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(j.detail || `HTTP ${r.status}`);
      return j;
    },
    async removeDoc(id) {
      const r = await fetch(`api/documents/${encodeURIComponent(id)}`, { method: 'DELETE' });
      if (!r.ok) throw new Error('刪除失敗');
    },
    async evalResults() {
      if (this.isStatic) return this.data.eval;
      const r = await fetch('api/eval'); if (!r.ok) throw new Error('尚未產生評估結果'); return r.json();
    },
    async chatStream(question, history, onEvent, signal) {
      if (this.isStatic) {
        const res = this.engine.answerOffline(question);
        const t0 = performance.now();
        onEvent({ type: 'meta', mode: 'static', provider: null, model: null });
        onEvent({ type: 'retrieval', hits: res.retrieval });
        if (res.tool && res.tool_result) {
          onEvent({ type: 'tool_call', id: 'st_0', name: res.tool, arguments: res.arguments });
          onEvent({ type: 'tool_result', id: 'st_0', name: res.tool, result: res.tool_result });
        }
        const text = res.answer;
        for (let i = 0; i < text.length; i += 8) {
          if (signal && signal.aborted) break;
          onEvent({ type: 'token', text: text.slice(i, i + 8) });
          await new Promise((r) => setTimeout(r, 8));
        }
        onEvent({ type: 'done', mode: 'static', answer: text, citations: res.citations, invalid_citations: [], usage: { input_tokens: 0, output_tokens: 0 }, latency_ms: Math.round(performance.now() - t0), steps: 1, warnings: [] });
        return;
      }
      const resp = await fetch('api/chat/stream', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ question, history }), signal });
      if (!resp.ok || !resp.body) { const j = await resp.json().catch(() => ({})); throw new Error(j.detail ? JSON.stringify(j.detail) : `HTTP ${resp.status}`); }
      const reader = resp.body.getReader(); const dec = new TextDecoder(); let buf = '';
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        let idx;
        while ((idx = buf.indexOf('\n\n')) >= 0) {
          const block = buf.slice(0, idx); buf = buf.slice(idx + 2);
          const data = block.split('\n').filter((l) => l.startsWith('data:')).map((l) => l.slice(5).trim()).join('');
          if (data) { try { onEvent(JSON.parse(data)); } catch (e) { /* ignore malformed */ } }
        }
      }
    },
  };

  // ================================================================ helpers
  const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  function inline(s) {
    return esc(s)
      .replace(/`([^`]+)`/g, '<code>$1</code>')
      .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
      .replace(/\[(\d{1,2})\](?!\()/g, '<button class="cite" data-n="$1" title="查看出處">$1</button>');
  }
  function renderMd(src) {
    const lines = String(src || '').replace(/\r/g, '').split('\n');
    let html = ''; let list = null; let para = []; let i = 0;
    const flushPara = () => { if (para.length) { html += '<p>' + para.map(inline).join('<br>') + '</p>'; para = []; } };
    const closeList = () => { if (list) { html += `</${list}>`; list = null; } };
    while (i < lines.length) {
      const line = lines[i];
      if (/^```/.test(line)) {
        flushPara(); closeList(); const buf = []; i++;
        while (i < lines.length && !/^```/.test(lines[i])) { buf.push(lines[i]); i++; }
        html += '<pre><code>' + esc(buf.join('\n')) + '</code></pre>'; i++; continue;
      }
      if (/^\s*\|.*\|\s*$/.test(line)) {
        flushPara(); closeList(); const rows = [];
        while (i < lines.length && /^\s*\|.*\|\s*$/.test(lines[i])) { rows.push(lines[i]); i++; }
        const cells = (l) => l.trim().replace(/^\||\|$/g, '').split('|').map((c) => c.trim());
        const body = rows.filter((rw) => !/^\s*\|?\s*:?-{2,}/.test(rw));
        html += '<table class="data">' + body.map((rw, k) => '<tr>' + cells(rw).map((c) => (k === 0 ? `<th>${inline(c)}</th>` : `<td>${inline(c)}</td>`)).join('') + '</tr>').join('') + '</table>';
        continue;
      }
      let m;
      if ((m = line.match(/^(#{1,4})\s+(.*)$/))) { flushPara(); closeList(); html += `<h4>${inline(m[2])}</h4>`; }
      else if ((m = line.match(/^\s*[-*•]\s+(.*)$/))) { flushPara(); if (list !== 'ul') { closeList(); html += '<ul>'; list = 'ul'; } html += `<li>${inline(m[1])}</li>`; }
      else if ((m = line.match(/^\s*\d+[.)]\s+(.*)$/))) { flushPara(); if (list !== 'ol') { closeList(); html += '<ol>'; list = 'ol'; } html += `<li>${inline(m[1])}</li>`; }
      else if (/^\s*>\s?/.test(line)) { flushPara(); closeList(); html += `<p class="muted">${inline(line.replace(/^\s*>\s?/, ''))}</p>`; }
      else if (!line.trim()) { flushPara(); closeList(); }
      else { closeList(); para.push(line); }
      i++;
    }
    flushPara(); closeList();
    return html;
  }

  const TOOL_NAMES = { closed_box_response: '密閉箱響應', vented_box_response: '低音反射箱響應', helmholtz_resonance: '亥姆霍茲共振', wireless_power_link: '無線充電鏈路', search_knowledge_base: '知識庫搜尋', fr_limit_check: '頻響 Limit 檢查', analyze_signal: '訊號分析' };
  const LABELS = {
    alpha: '順性比 α', fc_hz: '系統共振 fc (Hz)', qtc: '系統 Q 值 Qtc', f3_hz: '-3 dB 頻率 f3 (Hz)', ebp: 'EBP', vb_for_target_qtc_l: '目標 Qtc 所需容積 (L)',
    'peak.frequency_hz': '峰值頻率 (Hz)', 'peak.gain_db': '峰值增益 (dB)', h: '調諧比 h', max_passband_gain_db: '通帶最大增益 (dB)',
    'closed_box_same_volume.fc_hz': '同容積密閉箱 fc (Hz)', 'closed_box_same_volume.qtc': '同容積密閉箱 Qtc', 'closed_box_same_volume.f3_hz': '同容積密閉箱 f3 (Hz)',
    'coefficients.a1': 'a1', 'coefficients.a2': 'a2', 'coefficients.a3': 'a3', 'port.diameter_mm': '導管直徑 (mm)', 'port.n_ports': '導管數量', 'port.effective_length_mm': '導管等效長度 (mm)', 'port.end_correction_mm': '端點修正 (mm)', 'port.physical_length_mm': '導管物理長度 (mm)',
    resonance_hz: '共振頻率 (Hz)', speed_of_sound_m_s: '音速 (m/s)', neck_area_mm2: '頸部截面積 (mm²)', end_correction_mm: '端點修正 (mm)', effective_length_mm: '等效頸長 (mm)', acoustic_mass_kg_m4: '聲質量 (kg/m⁴)', acoustic_compliance_m5_n: '聲順性 (m⁵/N)', wavelength_mm: '共振波長 (mm)', required_neck_length_mm: '目標頻率所需頸長 (mm)',
    mutual_inductance_uh: '互感 M (µH)', c1_nf: '補償電容 C1 (nF)', c2_nf: '補償電容 C2 (nF)', r1_ohm: 'R1 (Ω)', r2_ohm: 'R2 (Ω)', q1: 'Q1', q2: 'Q2', figure_of_merit_kQ: 'k·√(Q1Q2)', eta_max_pct: '效率上限 η_max (%)', rl_opt_ohm: '最佳負載 RL,opt (Ω)', eta_at_rl_pct: '指定負載效率 (%)', zin_at_resonance_ohm: '輸入阻抗 (Ω)', p_in_w: '輸入功率 (W)', p_out_w: '輸出功率 (W)', i1_rms_a: '發射端電流 (A rms)', k_required_for_target: '目標效率所需 k',
    dc_offset: 'DC 偏移', rms_ac: 'RMS（交流）', peak_ac: '峰值（交流）', crest_factor: '峰值因數', frequency_resolution_hz: '頻率解析度 (Hz)', fundamental_hz: '主頻 (Hz)', fundamental_amplitude: '主頻幅值', thd_pct: 'THD (%)', thd_n_pct: 'THD+N (%)', snr_db: 'SNR (dB)',
  };
  function flatten(obj, prefix = '', out = []) {
    for (const [k, v] of Object.entries(obj || {})) {
      const key = prefix ? `${prefix}.${k}` : k;
      if (v === null || v === undefined) continue;
      if (Array.isArray(v)) continue;
      if (typeof v === 'object') flatten(v, key, out);
      else out.push({ key, label: LABELS[key] || key, value: v });
    }
    return out;
  }
  const fmtNum = (v) => (typeof v === 'number' ? (Math.abs(v) >= 1e5 || (Math.abs(v) < 1e-3 && v !== 0) ? v.toExponential(3) : String(Number(v.toPrecision(6)))) : String(v));

  // ---------------------------------------------------------------- charts
  const PALETTE = ['#0f766e', '#2554c7', '#c2410c', '#7c3aed', '#be123c', '#0e7490', '#4d7c0f'];
  function niceLogTick(v) {
    const e = Math.pow(10, Math.floor(Math.log10(v) + 1e-9)); const m = Math.round(v / e);
    if ([1, 2, 5].includes(m) && Math.abs(v - m * e) < 1e-6 * e) return v >= 1000 ? `${v / 1000}k` : (v < 1 ? String(Number(v.toPrecision(2))) : String(v));
    return '';
  }
  function buildChartConfig(c) {
    const raw = JSON.parse(JSON.stringify(toRaw(c)));
    const datasets = []; let ci = 0;
    const allY = [];
    raw.series.forEach((s) => {
      const st = s.style || 'line';
      let color; let width = 2; let dash = [];
      if (st === 'reference') { color = '#18212f'; width = 2.2; }
      else if (st === 'limit') { color = '#d97706'; dash = [6, 4]; width = 1.6; }
      else if (st === 'unit_pass') { color = 'rgba(37,84,199,0.28)'; width = 1; }
      else if (st === 'unit_fail') { color = '#dc2626'; width = 1.8; }
      else if (st === 'dashed') { color = '#64748b'; dash = [6, 4]; }
      else { color = PALETTE[ci++ % PALETTE.length]; }
      const data = raw.x.map((x, j) => ({ x, y: s.y[j] }));
      data.forEach((p) => { if (p.y !== null && isFinite(p.y)) allY.push(p.y); });
      datasets.push({ label: s.name, data, borderColor: color, backgroundColor: color, borderWidth: width, borderDash: dash, pointRadius: 0, spanGaps: false, tension: 0, order: st === 'unit_pass' ? 5 : 1 });
    });
    const xmin = raw.x[0]; const xmax = raw.x[raw.x.length - 1];
    const ymin = allY.length ? Math.min(...allY) : 0; const ymax = allY.length ? Math.max(...allY) : 1;
    (raw.ref_lines || []).forEach((rl) => datasets.push({ label: rl.label, data: [{ x: xmin, y: rl.y }, { x: xmax, y: rl.y }], borderColor: '#94a3b8', borderDash: [3, 3], borderWidth: 1, pointRadius: 0 }));
    (raw.ref_lines_x || []).forEach((rl) => datasets.push({ label: rl.label, data: [{ x: rl.x, y: ymin }, { x: rl.x, y: ymax }], borderColor: '#94a3b8', borderDash: [3, 3], borderWidth: 1, pointRadius: 0 }));
    if (raw.marker && raw.series.length) {
      const s0 = raw.series[0]; let best = 0;
      raw.x.forEach((x, j) => { if (Math.abs(Math.log(x) - Math.log(raw.marker.x)) < Math.abs(Math.log(raw.x[best]) - Math.log(raw.marker.x))) best = j; });
      datasets.push({ label: '目前設計', type: 'scatter', data: [{ x: raw.marker.x, y: s0.y[best] }], backgroundColor: '#dc2626', borderColor: '#dc2626', pointRadius: 5 });
    }
    const many = datasets.length > 8;
    return {
      type: 'line',
      data: { datasets },
      options: {
        animation: false, parsing: false, normalized: true, responsive: true, maintainAspectRatio: false,
        interaction: { mode: 'nearest', intersect: false, axis: 'x' },
        plugins: {
          title: { display: true, text: raw.title, font: { size: 13, weight: '600' }, color: '#344054' },
          legend: { display: !many, labels: { boxWidth: 12, font: { size: 11.5 } } },
          tooltip: { enabled: !many || true, callbacks: { label: (ctx) => `${ctx.dataset.label}: ${fmtNum(ctx.parsed.y)}` } },
        },
        scales: {
          x: { type: raw.log_x ? 'logarithmic' : 'linear', min: (!raw.log_x && xmin >= 0 && xmin < 0.05 * xmax) ? 0 : xmin, max: xmax, title: { display: true, text: raw.x_label }, ticks: raw.log_x ? { callback: niceLogTick, autoSkip: false, maxRotation: 0 } : { maxRotation: 0, includeBounds: false } },
          y: { title: { display: true, text: raw.y_label } },
        },
      },
    };
  }

  // ============================================================ components
  const ChartBox = {
    props: { chart: Object, tall: Boolean },
    template: '<div class="chart-box" :class="{ tall: tall }"><canvas ref="cv"></canvas></div>',
    mounted() { this.draw(); },
    watch: { chart() { this.draw(); } },
    beforeUnmount() { if (this.inst) this.inst.destroy(); },
    methods: { draw() { if (this.inst) { this.inst.destroy(); this.inst = null; } if (this.chart && this.$refs.cv) this.inst = new Chart(this.$refs.cv, buildChartConfig(this.chart)); } },
  };

  const MdView = {
    props: { text: String },
    emits: ['cite'],
    template: '<div class="md" v-html="html" @click="onClick"></div>',
    computed: { html() { return renderMd(this.text); } },
    methods: { onClick(e) { const b = e.target.closest && e.target.closest('.cite'); if (b) this.$emit('cite', Number(b.dataset.n)); } },
  };

  const ToolResult = {
    components: { ChartBox },
    props: { result: Object, compact: Boolean },
    computed: {
      rows() { return flatten(this.result && this.result.results); },
      title() { return TOOL_NAMES[this.result && this.result.tool] || (this.result && this.result.tool); },
      sens() { return (this.result && this.result.results && this.result.results.sensitivity) || null; },
    },
    methods: { fmt: fmtNum },
    template: `
      <div>
        <table class="data" v-if="rows.length">
          <tr v-for="r in rows" :key="r.key"><td>{{ r.label }}</td><td class="num"><strong>{{ fmt(r.value) }}</strong></td></tr>
        </table>
        <div v-if="sens && sens.length" style="margin-top:8px">
          <div class="small muted">製造公差敏感度（各參數 ±10%）</div>
          <table class="data"><tr><th>參數</th><th class="num">-10%</th><th class="num">+10%</th><th class="num">變化</th></tr>
            <tr v-for="s in sens" :key="s.parameter"><td>{{ s.parameter }}</td><td class="num">{{ s.minus_10pct_hz }} Hz</td><td class="num">{{ s.plus_10pct_hz }} Hz</td><td class="num">{{ s.change_pct[0] }}% / {{ s.change_pct[1] }}%</td></tr>
          </table>
        </div>
        <ul v-if="result.interpretation && result.interpretation.length" style="margin:8px 0 4px; padding-left:20px">
          <li v-for="(t, i) in result.interpretation" :key="i">{{ t }}</li>
        </ul>
        <details v-if="result.assumptions && result.assumptions.length"><summary>模型假設</summary>
          <ul style="margin:4px 0; padding-left:20px" class="small"><li v-for="(t, i) in result.assumptions" :key="i">{{ t }}</li></ul>
        </details>
        <template v-if="!compact"><ChartBox v-for="(c, i) in result.charts" :key="i" :chart="c" /></template>
        <ChartBox v-else-if="result.charts && result.charts.length" :chart="result.charts[0]" />
      </div>`,
  };

  const HitsTable = {
    props: { hits: Array },
    template: `
      <table class="data small">
        <tr><th>#</th><th>文件 / 章節</th><th class="num">BM25</th><th class="num">Dense</th><th class="num">RRF</th></tr>
        <tr v-for="h in hits" :key="h.chunk_id">
          <td>{{ h.rank }}</td>
          <td><div><strong>{{ h.section }}</strong> <span v-if="h.boosted" class="tag blue" title="查詢中的代號出現在文件標題，優先排序">代號加權</span></div><div class="muted">{{ h.doc_title }}</div></td>
          <td class="num">{{ h.scores.bm25 }}<span v-if="h.ranks.bm25" class="muted"> (#{{ h.ranks.bm25 }})</span></td>
          <td class="num">{{ h.scores.dense ?? '—' }}<span v-if="h.ranks.dense" class="muted"> (#{{ h.ranks.dense }})</span></td>
          <td class="num">{{ h.scores.rrf ?? '—' }}</td>
        </tr>
      </table>`,
  };

  // ================================================================== icons
  const ICON = {
    chat: '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>',
    wave: '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M2 12h3l3-8 4 16 3-8h7"/></svg>',
    bolt: '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M13 2 3 14h9l-1 8 10-12h-9z"/></svg>',
    chart: '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 3v18h18"/><path d="m7 15 4-4 3 3 5-6"/></svg>',
    check: '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M9 11l3 3 8-8"/><path d="M20 12v7a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h9"/></svg>',
    book: '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20V3H6.5A2.5 2.5 0 0 0 4 5.5z"/><path d="M4 19.5V21h16"/></svg>',
    flask: '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M9 3h6M10 3v6L4 19a2 2 0 0 0 2 3h12a2 2 0 0 0 2-3l-6-10V3"/></svg>',
    info: '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><path d="M12 16v-4M12 8h.01"/></svg>',
  };

  const EXAMPLES = [
    'Fs=40Hz、Qts=0.35、Vas=30L 的單體放進 15L 密閉箱，Qtc 和 f3 是多少？',
    'Fs=30Hz、Qts=0.38、Vas=60L、Vb=40L、fb=32Hz 的倒相箱，導管直徑 75 mm 要多長？',
    '耳機前腔 0.2 cc、導管直徑 2 mm、長度 5 mm 的亥姆霍茲共振頻率？',
    '無線充電 L1=24uH、L2=12uH、k=0.3、f=140kHz、Q1=80、Q2=50，最大效率多少？',
    '量產頻響低頻不足可能是什麼原因？',
    '為什麼入耳式耳機的目標曲線在 3 kHz 附近有一個峰？',
    '鈑金折彎內半徑最小要多少？',
  ];
  const FORM_DEFAULTS = {
    closed_box_response: { fs_hz: 40, qts: 0.35, vas_l: 30, vb_l: 15, qes: 0.4, target_qtc: '' },
    vented_box_response: { fs_hz: 30, qts: 0.38, vas_l: 60, vb_l: 40, fb_hz: 32, ql: 7, port_diameter_mm: 75, n_ports: 1, qes: '' },
    helmholtz_resonance: { volume_cc: 0.2, neck_diameter_mm: 2, neck_length_mm: 5, n_necks: 1, end_condition: 'flanged_both', target_hz: '' },
    wireless_power_link: { l1_uh: 24, l2_uh: 12, k: 0.3, f_khz: 140, q1: 80, q2: 50, r1_ohm: '', r2_ohm: '', rl_ohm: 10, v_in_rms: 5, target_efficiency: 0.9 },
  };
  const REVIEW_EXAMPLES = {
    closed_box: { type: 'closed_box', fs_hz: 40, qts: 0.5, vas_l: 40, vb_l: 10, qes: 0.55, target_f3_hz: 60 },
    vented_box: { type: 'vented_box', fs_hz: 30, qts: 0.38, vas_l: 60, vb_l: 40, fb_hz: 32, port_diameter_mm: 75, qes: 0.42, target_f3_hz: 40 },
    wpt: { type: 'wpt', l1_uh: 10, l2_uh: 6, k: 0.15, f_khz: 360, q1: 60, q2: 30, rl_ohm: 20, target_efficiency: 0.85, standard: 'qi_v1' },
    helmholtz: { type: 'helmholtz', volume_cc: 0.2, neck_diameter_mm: 1.0, neck_length_mm: 3, diameter_tolerance_pct: 5, allowed_band_hz: [1500, 2500] },
  };
  const END_LABELS = { flanged_both: '兩端法蘭（貼齊壁面）', flanged_one: '一端法蘭一端自由', unflanged_both: '兩端自由' };

  function promptFor(tool, a) {
    const v = (k) => a[k];
    if (tool === 'closed_box_response') return `請分析這個密閉箱設計：Fs=${v('fs_hz')}Hz、Qts=${v('qts')}、Vas=${v('vas_l')}L、Vb=${v('vb_l')}L${a.qes ? `、Qes=${a.qes}` : ''}。Qtc 和 f3 是多少？有什麼建議？`;
    if (tool === 'vented_box_response') return `請分析這個低音反射箱：Fs=${v('fs_hz')}Hz、Qts=${v('qts')}、Vas=${v('vas_l')}L、Vb=${v('vb_l')}L、fb=${v('fb_hz')}Hz${a.port_diameter_mm ? `，導管直徑 ${a.port_diameter_mm} mm` : ''}。f3 是多少？導管設計合理嗎？`;
    if (tool === 'helmholtz_resonance') return `請分析這個亥姆霍茲共振結構：腔體體積 ${v('volume_cc')} cc、孔徑 ${v('neck_diameter_mm')} mm、頸長 ${v('neck_length_mm')} mm。共振頻率在哪？公差敏感嗎？`;
    if (tool === 'wireless_power_link') return `請分析這組無線充電線圈：L1=${v('l1_uh')}uH、L2=${v('l2_uh')}uH、k=${v('k')}、f=${v('f_khz')}kHz${a.q1 ? `、Q1=${a.q1}` : ''}${a.q2 ? `、Q2=${a.q2}` : ''}${a.r1_ohm ? `、R1=${a.r1_ohm}Ω` : ''}${a.r2_ohm ? `、R2=${a.r2_ohm}Ω` : ''}${a.rl_ohm ? `、負載 ${a.rl_ohm} Ω` : ''}${a.target_efficiency ? `，目標 ${Math.round(a.target_efficiency * 100)}% 效率` : ''}。效率上限與改善方向？`;
    return '';
  }

  // ================================================================== root
  const App = {
    components: { ChartBox, MdView, ToolResult, HitsTable },
    data() {
      return {
        ready: false, initError: null, cfg: null, isStatic: false, tab: 'chat', icons: ICON, examples: EXAMPLES,
        messages: [], input: '', busy: false, controller: null, activeCite: null,
        calcTool: 'closed_box_response', forms: JSON.parse(JSON.stringify(FORM_DEFAULTS)), calcResults: {}, calcErrors: {}, calcBusy: false,
        frSample: 'fr_batch_20units.csv', frText: '', frName: '', frNorm: 1000, frResult: null, frError: null, frBusy: false,
        sigSample: 'vibration_accel.csv', sigText: '', sigName: '', sigFs: '', sigResult: null, sigError: null, sigBusy: false,
        reviewType: 'closed_box', reviewText: JSON.stringify(REVIEW_EXAMPLES.closed_box, null, 2), reviewUseLlm: true, reviewResult: null, reviewError: null, reviewBusy: false,
        docs: [], kbStats: null, docDetail: null, searchQuery: '倒相箱的導管太長放不進箱子怎麼辦？', searchSyn: true, cmp: null, cmpBusy: false, uploadMsg: null, uploadErr: null, uploadBusy: false, dragOver: false,
        evalData: null, evalError: null, endLabels: END_LABELS,
      };
    },
    computed: {
      mode() { return this.cfg ? this.cfg.mode : 'offline'; },
      modeLabel() { return this.mode === 'llm' ? `LLM 模式：${this.cfg.model}` : this.mode === 'static' ? '瀏覽器展示版（離線）' : '離線模式（未設定 API 金鑰）'; },
      toolSpecs() { const o = {}; (this.cfg ? this.cfg.tools : []).forEach((t) => { o[t.name] = t; }); return o; },
      calcSpec() { return this.toolSpecs[this.calcTool]; },
      wptSpec() { return this.toolSpecs.wireless_power_link; },
      lastAssistant() { for (let i = this.messages.length - 1; i >= 0; i--) if (this.messages[i].role === 'assistant') return { msg: this.messages[i], idx: i }; return null; },
      sideCitations() { const t = this.activeCite ? this.messages[this.activeCite.idx] : (this.lastAssistant && this.lastAssistant.msg); return (t && t.done && t.done.citations) || []; },
      activeN() { return this.activeCite ? this.activeCite.n : null; },
      frBatch() { return this.frResult && this.frResult.results.batch; },
    },
    async mounted() {
      try {
        await api.init(); this.cfg = api.config; this.isStatic = api.isStatic; this.ready = true;
        if (this.mode !== 'llm') this.reviewUseLlm = false;
      } catch (e) { this.initError = String(e.message || e); }
    },
    methods: {
      fmt: fmtNum,
      toolName(n) { return TOOL_NAMES[n] || n; },
      go(t) { this.tab = t; if (t === 'kb' && !this.docs.length) this.loadDocs(); if (t === 'eval' && !this.evalData) this.loadEval(); },
      // ------------------------------------------------------------- chat
      async send(text) {
        const q = (text !== undefined ? text : this.input).trim();
        if (!q || this.busy) return;
        this.tab = 'chat'; this.input = ''; this.activeCite = null;
        const history = this.messages.filter((m) => m.content).slice(-6).map((m) => ({ role: m.role, content: m.content.slice(0, 4000) }));
        this.messages.push({ role: 'user', content: q });
        const msg = { role: 'assistant', content: '', retrieval: [], tools: [], meta: null, done: null, warnings: [], error: null, streaming: true };
        this.messages.push(msg);
        const live = this.messages[this.messages.length - 1];
        this.busy = true; this.controller = new AbortController();
        this.$nextTick(this.scrollDown);
        try {
          await api.chatStream(q, history, (ev) => this.onEvent(live, ev), this.controller.signal);
        } catch (e) {
          if (e.name !== 'AbortError') live.error = String(e.message || e);
        } finally {
          live.streaming = false; this.busy = false; this.controller = null; this.$nextTick(this.scrollDown);
        }
      },
      stop() { if (this.controller) this.controller.abort(); },
      onEvent(m, ev) {
        switch (ev.type) {
          case 'meta': m.meta = ev; break;
          case 'retrieval': m.retrieval = markRaw(ev.hits || []); break;
          case 'token': m.content += ev.text; this.scrollDownSoon(); break;
          case 'tool_call': m.tools.push({ id: ev.id, name: ev.name, arguments: ev.arguments, result: null, error: null }); break;
          case 'tool_result': { const t = m.tools.find((x) => x.id === ev.id) || m.tools[m.tools.length - 1]; if (t) { t.result = ev.result ? markRaw(ev.result) : null; t.error = ev.error || null; } break; }
          case 'warning': m.warnings.push(ev.message); break;
          case 'error': m.error = ev.message; break;
          case 'done': m.done = markRaw(ev); if (ev.answer && !m.content) m.content = ev.answer; (ev.warnings || []).forEach((w) => { if (!m.warnings.includes(w)) m.warnings.push(w); }); break;
          default: break;
        }
      },
      scrollDown() { const el = this.$refs.msgs; if (el) el.scrollTop = el.scrollHeight; },
      scrollDownSoon() { if (this._sd) return; this._sd = setTimeout(() => { this._sd = null; this.scrollDown(); }, 60); },
      showCite(idx, n) { this.activeCite = { idx, n }; this.$nextTick(() => { const el = document.getElementById(`src-${n}`); if (el) el.scrollIntoView({ behavior: 'smooth', block: 'nearest' }); }); },
      clearChat() { this.messages = []; this.activeCite = null; },
      onKey(e) { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); this.send(); } },
      usageText(d) { if (!d || !d.usage) return ''; const u = d.usage; if (!u.input_tokens && !u.output_tokens) return ''; return `tokens ${u.estimated ? '≈' : ''}${u.input_tokens} 入 / ${u.output_tokens} 出`; },
      // ------------------------------------------------------- calculators
      args(tool) {
        const spec = this.toolSpecs[tool]; const f = this.forms[tool]; const out = {};
        for (const [k, p] of Object.entries(spec.parameters.properties)) {
          const v = f[k]; if (v === '' || v === null || v === undefined) continue;
          out[k] = p.type === 'string' ? v : Number(v);
        }
        return out;
      },
      async calc(tool) {
        this.calcBusy = true; this.calcErrors[tool] = null;
        try { this.calcResults[tool] = markRaw(await api.tool(tool, this.args(tool))); }
        catch (e) { this.calcErrors[tool] = String(e.message || e); this.calcResults[tool] = null; }
        finally { this.calcBusy = false; }
      },
      askAI(tool) { this.send(promptFor(tool, this.args(tool))); },
      isReq(spec, k) { return (spec.parameters.required || []).includes(k); },
      // ----------------------------------------------------------- measure
      async fetchSample(name) { const r = await fetch(`samples/${name}`); if (!r.ok) throw new Error(`無法載入範例 ${name}`); return r.text(); },
      onFile(e, kind) {
        const file = e.target.files[0]; if (!file) return;
        const rd = new FileReader();
        rd.onload = () => { if (kind === 'fr') { this.frText = rd.result; this.frName = file.name; this.runFR(); } else { this.sigText = rd.result; this.sigName = file.name; this.runSig(); } };
        rd.readAsText(file);
      },
      async runFR(useSample) {
        this.frBusy = true; this.frError = null;
        try {
          if (useSample || !this.frText) { this.frText = await this.fetchSample(this.frSample); this.frName = this.frSample; }
          this.frResult = markRaw(await api.analyzeFR(this.frText, this.frNorm === '' ? null : Number(this.frNorm)));
        } catch (e) { this.frError = String(e.message || e); this.frResult = null; } finally { this.frBusy = false; }
      },
      askFR() {
        const r = this.frResult; if (!r) return;
        const bad = r.results.units.filter((u) => !u.pass).slice(0, 4).map((u) => `${u.unit}${u.fail_ranges.length ? `在 ${u.fail_ranges.map((g) => `${g.f_start_hz}–${g.f_end_hz} Hz（${g.worst_dev_db} dB）`).join('、')} 超標` : ''}${u.sensitivity_pass ? '' : '靈敏度超出範圍'}`).join('；');
        this.send(`量產頻響 limit 檢查結果：良率 ${r.results.yield_pct}%。${bad}。請說明這些頻響不良可能的原因、該怎麼驗證，以及 limit mask 是否需要調整。`);
      },
      async runSig(useSample) {
        this.sigBusy = true; this.sigError = null;
        try {
          if (useSample || !this.sigText) { this.sigText = await this.fetchSample(this.sigSample); this.sigName = this.sigSample; }
          this.sigResult = markRaw(await api.analyzeSignal(this.sigText, this.sigFs === '' ? null : Number(this.sigFs)));
        } catch (e) { this.sigError = String(e.message || e); this.sigResult = null; } finally { this.sigBusy = false; }
      },
      askSig() {
        const r = this.sigResult && this.sigResult.results; if (!r) return;
        this.send(`感測器訊號分析結果：主頻 ${r.fundamental_hz} Hz、THD ${r.thd_pct}%、峰值因數 ${r.crest_factor}、SNR ${r.snr_db} dB。這代表什麼？峰值因數高可能是什麼原因？`);
      },
      // ------------------------------------------------------------ review
      setReviewType(t) { this.reviewType = t; this.reviewText = JSON.stringify(REVIEW_EXAMPLES[t], null, 2); this.reviewResult = null; this.reviewError = null; },
      async runReview() {
        this.reviewBusy = true; this.reviewError = null;
        try { const spec = JSON.parse(this.reviewText); this.reviewResult = markRaw(await api.review(spec, this.reviewUseLlm)); }
        catch (e) { this.reviewError = e instanceof SyntaxError ? `JSON 格式錯誤：${e.message}` : String(e.message || e); this.reviewResult = null; }
        finally { this.reviewBusy = false; }
      },
      keyRows(obj) { return flatten(obj); },
      // ---------------------------------------------------------------- KB
      async loadDocs() { const d = await api.documents(); this.docs = d.documents; this.kbStats = d.stats; },
      async openDoc(id) { this.docDetail = markRaw(await api.document(id)); },
      async runCompare() {
        if (!this.searchQuery.trim()) return;
        this.cmpBusy = true;
        try {
          const modes = this.isStatic ? ['bm25'] : ['bm25', 'dense', 'hybrid'];
          const res = await Promise.all(modes.map((m) => api.search(this.searchQuery, m, this.searchSyn)));
          this.cmp = markRaw(res.map((r, i) => ({ mode: modes[i], hits: r.hits, latency: r.latency_ms })));
        } finally { this.cmpBusy = false; }
      },
      async doUpload(file) {
        if (!file) return;
        this.uploadBusy = true; this.uploadMsg = null; this.uploadErr = null;
        try { const r = await api.upload(file); this.uploadMsg = `已加入「${r.title}」（${r.kind}），知識庫共 ${r.stats.chunks} 個片段。可以直接到 AI 助理提問。`; await this.loadDocs(); }
        catch (e) { this.uploadErr = String(e.message || e); } finally { this.uploadBusy = false; }
      },
      onDrop(e) { this.dragOver = false; const f = e.dataTransfer.files[0]; this.doUpload(f); },
      async removeDoc(id) { if (!confirm('確定要從知識庫移除這份上傳文件？')) return; await api.removeDoc(id); this.docDetail = null; await this.loadDocs(); },
      modeName(m) { return { bm25: 'BM25（稀疏）', dense: 'Dense（LSA / Embedding）', hybrid: 'Hybrid（RRF 融合）' }[m] || m; },
      // -------------------------------------------------------------- eval
      async loadEval() { try { this.evalData = markRaw(await api.evalResults()); } catch (e) { this.evalError = String(e.message || e); } },
      pct(v) { return v === null || v === undefined ? '—' : (v * 100).toFixed(0) + '%'; },
      f2(v) { return v === null || v === undefined ? '—' : v.toFixed(2); },
      md: renderMd,
    },
    template: `
<div v-if="initError" class="main"><div class="error-box">初始化失敗：{{ initError }}</div></div>
<div v-else-if="!ready" class="main"><div class="empty">載入中…</div></div>
<div v-else class="shell">
  <header class="topbar">
    <div class="brand">
      <div class="brand-mark"><svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2.2" stroke-linecap="round"><path d="M3 12h2M7 8v8M11 5v14M15 8v8M19 11v2"/></svg></div>
      <div>Acoustic Design Assistant<small>電聲與無線充電工程 AI 設計助理 · RAG + Function Calling</small></div>
    </div>
    <div class="spacer"></div>
    <span class="badge" :class="mode === 'llm' ? 'llm' : (mode === 'static' ? 'static' : 'offline')"><span class="dot"></span>{{ modeLabel }}</span>
    <span class="badge neutral" v-if="cfg.knowledge">知識庫 {{ cfg.knowledge.documents }} 份 / {{ cfg.knowledge.chunks }} 片段</span>
  </header>

  <nav class="nav">
    <div class="group">助理</div>
    <button :class="{active: tab==='chat'}" @click="go('chat')"><span v-html="icons.chat"></span>AI 設計助理</button>
    <div class="group">設計工具</div>
    <button :class="{active: tab==='acoustics'}" @click="go('acoustics')"><span v-html="icons.wave"></span>聲學計算</button>
    <button :class="{active: tab==='wpt'}" @click="go('wpt')"><span v-html="icons.bolt"></span>無線充電</button>
    <button :class="{active: tab==='measure'}" @click="go('measure')"><span v-html="icons.chart"></span>量測資料分析</button>
    <button :class="{active: tab==='review'}" @click="go('review')"><span v-html="icons.check"></span>設計審查 DRC</button>
    <div class="group">RAG</div>
    <button :class="{active: tab==='kb'}" @click="go('kb')"><span v-html="icons.book"></span>知識庫與檢索</button>
    <button :class="{active: tab==='eval'}" @click="go('eval')"><span v-html="icons.flask"></span>檢索品質評估</button>
    <button :class="{active: tab==='about'}" @click="go('about')"><span v-html="icons.info"></span>系統架構</button>
    <div class="foot">示範知識庫為原創整理筆記，量測資料為合成資料；數值僅供設計初期參考，請以規格書與實測為準。</div>
  </nav>

  <main class="main">
    <!-- ============================== CHAT ============================== -->
    <section v-show="tab==='chat'">
      <div class="chat-layout">
        <div class="chat-col">
          <div class="messages" ref="msgs">
            <div v-if="!messages.length" class="empty">
              <div class="big">工程問題直接問，計算交給工具、出處交給知識庫</div>
              <div style="margin-bottom:14px">{{ mode==='llm' ? '已連接 LLM：會自動檢索、呼叫物理計算工具並附上出處。' : (isStatic ? '這是 GitHub Pages 線上展示版，不連接 LLM（靜態網頁無法安全保存 API 金鑰），改以規則判斷意圖、程式計算並擷取知識庫原文；在本機執行完整版並設定 API 金鑰或 Ollama 後，才由 LLM 回答。' : '目前為離線模式：以規則判斷意圖、程式計算並擷取知識庫原文（設定 API 金鑰後可啟用 LLM）。') }}</div>
              <div style="max-width:760px;margin:0 auto">
                <button v-for="e in examples" :key="e" class="chip" @click="send(e)">{{ e }}</button>
              </div>
            </div>
            <div v-for="(m, idx) in messages" :key="idx" class="msg" :class="m.role">
              <div class="bubble" v-if="m.role==='user'">{{ m.content }}</div>
              <div class="bubble" v-else>
                <div v-for="w in m.warnings" :key="w" class="warn-box small">{{ w }}</div>
                <div v-for="t in m.tools" :key="t.id" class="tool-card">
                  <div class="head">🔧 呼叫工具：{{ toolName(t.name) }} <span class="tag blue">{{ t.name }}</span></div>
                  <div class="args">{{ JSON.stringify(t.arguments) }}</div>
                  <div v-if="t.error" class="error-box small">{{ t.error }}</div>
                  <details v-if="t.result && t.name==='search_knowledge_base'" open><summary>新增 {{ t.result.hits.length }} 筆檢索結果</summary><HitsTable :hits="t.result.hits" /></details>
                  <ToolResult v-else-if="t.result" :result="t.result" compact />
                </div>
                <MdView :text="m.content" :class="{ typing: m.streaming }" @cite="n => showCite(idx, n)" />
                <div v-if="m.error" class="error-box small">{{ m.error }}</div>
                <details v-if="m.retrieval && m.retrieval.length"><summary>檢索過程（{{ m.retrieval.length }} 筆，含 BM25 / Dense / RRF 分數）</summary><HitsTable :hits="m.retrieval" /></details>
                <div class="meta-line" v-if="m.done">
                  <span>{{ m.done.mode==='llm' ? ('LLM：' + (m.meta && m.meta.model)) : (m.done.mode==='static' ? '瀏覽器引擎（離線）' : '離線模式') }}</span>
                  <span>延遲 {{ m.done.latency_ms }} ms</span>
                  <span v-if="m.done.steps">步驟 {{ m.done.steps }}</span>
                  <span v-if="usageText(m.done)">{{ usageText(m.done) }}</span>
                  <span v-if="m.done.citations">引用 {{ m.done.citations.length }} 處</span>
                </div>
              </div>
            </div>
          </div>
          <div class="composer">
            <textarea v-model="input" @keydown="onKey" placeholder="例如：Fs=40Hz、Qts=0.35、Vas=30L 放進 15L 密閉箱的 f3？（Enter 送出，Shift+Enter 換行）"></textarea>
            <div class="bar">
              <span class="small muted">{{ isStatic ? '瀏覽器展示版：檢索與計算都在你的瀏覽器執行，不需伺服器。' : (mode==='llm' ? '回答以 SSE 串流；數值一律由工具計算。' : '離線模式：未使用 LLM。') }}</span>
              <span class="row">
                <button class="btn ghost sm" @click="clearChat" :disabled="busy || !messages.length">清除</button>
                <button class="btn ghost sm" v-if="busy" @click="stop">停止</button>
                <button class="btn" @click="send()" :disabled="busy || !input.trim()">送出</button>
              </span>
            </div>
          </div>
        </div>
        <aside class="side">
          <div class="card" style="padding:12px 14px">
            <h3 style="margin-bottom:8px">引用來源</h3>
            <div v-if="!sideCitations.length" class="small muted">回答中的 <span class="cite">1</span> 標記可點選，這裡會顯示對應的知識庫原文。</div>
            <div v-for="c in sideCitations" :key="c.n" :id="'src-' + c.n" class="source-item" :class="{active: activeN===c.n}">
              <div class="t"><span class="cite">{{ c.n }}</span> {{ c.section }}</div>
              <div class="s">{{ c.doc_title }}</div>
              <div class="body md" v-if="activeN===c.n || sideCitations.length<=2" v-html="md(c.text)"></div>
            </div>
          </div>
        </aside>
      </div>
    </section>

    <!-- ============================ ACOUSTICS ============================ -->
    <section v-show="tab==='acoustics'">
      <h2 class="page-title">聲學計算</h2>
      <p class="page-sub">Thiele–Small 箱體模型與亥姆霍茲共振；與 AI 助理呼叫的是同一套工具（同一份 JSON Schema）。</p>
      <div class="subtabs">
        <button :class="{active: calcTool==='closed_box_response'}" @click="calcTool='closed_box_response'">密閉箱</button>
        <button :class="{active: calcTool==='vented_box_response'}" @click="calcTool='vented_box_response'">低音反射（倒相）箱</button>
        <button :class="{active: calcTool==='helmholtz_resonance'}" @click="calcTool='helmholtz_resonance'">亥姆霍茲共振 / 導管 / 洩壓孔</button>
      </div>
      <div class="grid2" v-if="calcSpec">
        <div class="card">
          <h3>參數</h3>
          <div class="field" v-for="(p, k) in calcSpec.parameters.properties" :key="k">
            <label>{{ p.description }}<span class="req" v-if="isReq(calcSpec, k)">*</span></label>
            <select v-if="p.enum" v-model="forms[calcTool][k]"><option v-for="o in p.enum" :key="o" :value="o">{{ endLabels[o] || o }}</option></select>
            <input v-else type="number" step="any" v-model="forms[calcTool][k]" @keydown.enter="calc(calcTool)">
          </div>
          <div class="row"><button class="btn" @click="calc(calcTool)" :disabled="calcBusy">計算</button><button class="btn ghost" @click="askAI(calcTool)">請 AI 解讀 →</button></div>
        </div>
        <div class="card">
          <h3>結果</h3>
          <div v-if="calcErrors[calcTool]" class="error-box">{{ calcErrors[calcTool] }}</div>
          <ToolResult v-if="calcResults[calcTool]" :result="calcResults[calcTool]" />
          <div v-else-if="!calcErrors[calcTool]" class="muted">輸入參數後按「計算」。</div>
        </div>
      </div>
    </section>

    <!-- =============================== WPT =============================== -->
    <section v-show="tab==='wpt'">
      <h2 class="page-title">無線充電鏈路計算</h2>
      <p class="page-sub">串聯–串聯補償的兩線圈感應式鏈路：互感、補償電容、效率上限 η_max = k²Q1Q2/(1+√(1+k²Q1Q2))²、最佳負載與目標效率所需的 k。</p>
      <div class="grid2" v-if="wptSpec">
        <div class="card">
          <h3>參數</h3>
          <div class="field" v-for="(p, k) in wptSpec.parameters.properties" :key="k">
            <label>{{ p.description }}<span class="req" v-if="isReq(wptSpec, k)">*</span></label>
            <input type="number" step="any" v-model="forms.wireless_power_link[k]" @keydown.enter="calc('wireless_power_link')">
          </div>
          <div class="row"><button class="btn" @click="calc('wireless_power_link')" :disabled="calcBusy">計算</button><button class="btn ghost" @click="askAI('wireless_power_link')">請 AI 解讀 →</button></div>
        </div>
        <div class="card">
          <h3>結果</h3>
          <div v-if="calcErrors.wireless_power_link" class="error-box">{{ calcErrors.wireless_power_link }}</div>
          <ToolResult v-if="calcResults.wireless_power_link" :result="calcResults.wireless_power_link" />
          <div v-else-if="!calcErrors.wireless_power_link" class="muted">輸入參數後按「計算」。</div>
        </div>
      </div>
    </section>

    <!-- ============================= MEASURE ============================= -->
    <section v-show="tab==='measure'">
      <h2 class="page-title">量測資料分析</h2>
      <p class="page-sub">上傳 CSV（或使用合成範例），以 pandas / NumPy（瀏覽器版為等價 JS）計算 limit 判定、良率、Cpk 與 FFT 頻譜。</p>
      <div class="card">
        <h3>① 頻響 Limit Mask 檢查與批次良率</h3>
        <div class="row" style="margin-bottom:10px">
          <select class="input" style="width:auto" v-model="frSample"><option value="fr_batch_20units.csv">範例：20 顆批次（含 3 顆不良）</option><option value="fr_single_unit.csv">範例：單顆樣品</option></select>
          <button class="btn" @click="runFR(true)" :disabled="frBusy">分析範例</button>
          <label class="btn ghost">上傳 CSV<input type="file" accept=".csv,.txt" style="display:none" @change="onFile($event, 'fr')"></label>
          <span class="small muted">正規化頻率</span><input class="input" style="width:90px" type="number" v-model="frNorm"><span class="small muted">Hz</span>
          <button class="btn ghost" v-if="frResult" @click="askFR">請 AI 解讀 →</button>
        </div>
        <div class="small muted">CSV 格式：第一欄頻率（Hz），可選 target / upper / lower 欄，其餘每欄為一顆樣品的 SPL (dB)。</div>
        <div v-if="frError" class="error-box">{{ frError }}</div>
        <template v-if="frResult">
          <div class="grid-auto" style="margin:12px 0">
            <div class="kpi"><div class="label">檔案</div><div class="value" style="font-size:15px">{{ frName }}</div></div>
            <div class="kpi"><div class="label">良率</div><div class="value">{{ frResult.results.yield_pct }}<span class="unit">%</span></div></div>
            <div class="kpi" v-if="frBatch"><div class="label">樣品數 / 通過</div><div class="value">{{ frBatch.n_units }} / {{ frBatch.n_pass }}</div></div>
            <div class="kpi" v-if="frBatch && frBatch.sensitivity"><div class="label">靈敏度 Cpk</div><div class="value" :style="{color: frBatch.sensitivity.cpk < 1.33 ? 'var(--err)' : 'var(--ok)'}">{{ frBatch.sensitivity.cpk }}</div></div>
            <div class="kpi" v-if="frBatch"><div class="label">最常超標頻點</div><div class="value" v-if="frBatch.most_failed_freq_hz">{{ frBatch.most_failed_freq_hz }}<span class="unit">Hz</span></div><div class="value" v-else>{{ frBatch.max_fails_at_one_freq ? '分散' : '—' }}</div></div>
          </div>
          <ul style="margin:0 0 8px;padding-left:20px"><li v-for="t in frResult.interpretation" :key="t">{{ t }}</li></ul>
          <div class="charts-2"><ChartBox v-for="(c, i) in frResult.charts" :key="i" :chart="c" tall /></div>
          <h4>逐顆判定</h4>
          <div style="max-height:320px;overflow:auto">
            <table class="data">
              <tr><th>樣品</th><th>判定</th><th class="num">1 kHz 靈敏度</th><th class="num">最大偏差</th><th>超標頻段</th><th>可能原因（推測）</th></tr>
              <tr v-for="u in frResult.results.units" :key="u.unit">
                <td>{{ u.unit }}</td><td><span class="tag" :class="u.pass ? 'pass' : 'fail'">{{ u.pass ? 'PASS' : 'FAIL' }}</span></td>
                <td class="num">{{ u.sensitivity_db }} dB<span v-if="!u.sensitivity_pass" class="tag fail" style="margin-left:4px">超出</span></td>
                <td class="num">{{ u.max_abs_dev_db }} dB @ {{ u.worst_freq_hz }} Hz</td>
                <td><div v-for="g in u.fail_ranges" :key="g.f_start_hz">{{ g.f_start_hz }}–{{ g.f_end_hz }} Hz（{{ g.worst_dev_db }} dB）</div></td>
                <td class="small"><div v-for="d in u.diagnosis" :key="d">{{ d }}</div></td>
              </tr>
            </table>
          </div>
        </template>
      </div>
      <div class="card">
        <h3>② 感測器 / 音訊訊號分析（FFT、THD、SNR、峰值因數）</h3>
        <div class="row" style="margin-bottom:10px">
          <select class="input" style="width:auto" v-model="sigSample"><option value="vibration_accel.csv">範例：加速度計振動（含週期性敲擊）</option><option value="audio_1khz_thd.csv">範例：1 kHz 麥克風訊號（THD≈1%）</option></select>
          <button class="btn" @click="runSig(true)" :disabled="sigBusy">分析範例</button>
          <label class="btn ghost">上傳 CSV<input type="file" accept=".csv,.txt" style="display:none" @change="onFile($event, 'sig')"></label>
          <span class="small muted">取樣率（選填）</span><input class="input" style="width:110px" type="number" v-model="sigFs" placeholder="由時間欄推算"><span class="small muted">Hz</span>
          <button class="btn ghost" v-if="sigResult" @click="askSig">請 AI 解讀 →</button>
        </div>
        <div class="small muted">CSV 格式：time_s 欄（或填入取樣率）＋ 一個數值欄。</div>
        <div v-if="sigError" class="error-box">{{ sigError }}</div>
        <template v-if="sigResult">
          <div class="grid-auto" style="margin:12px 0">
            <div class="kpi"><div class="label">取樣率 / FFT 點數</div><div class="value" style="font-size:17px">{{ sigResult.inputs.fs_hz }} Hz / {{ sigResult.inputs.n_fft }}</div></div>
            <div class="kpi"><div class="label">主頻</div><div class="value">{{ sigResult.results.fundamental_hz }}<span class="unit">Hz</span></div></div>
            <div class="kpi"><div class="label">THD</div><div class="value">{{ sigResult.results.thd_pct }}<span class="unit">%</span></div></div>
            <div class="kpi"><div class="label">THD+N</div><div class="value">{{ sigResult.results.thd_n_pct }}<span class="unit">%</span></div></div>
            <div class="kpi"><div class="label">SNR</div><div class="value">{{ sigResult.results.snr_db }}<span class="unit">dB</span></div></div>
            <div class="kpi"><div class="label">峰值因數</div><div class="value">{{ sigResult.results.crest_factor }}</div></div>
            <div class="kpi"><div class="label">RMS（交流）</div><div class="value" style="font-size:17px">{{ sigResult.results.rms_ac }}</div></div>
          </div>
          <ul style="margin:0 0 8px;padding-left:20px"><li v-for="t in sigResult.interpretation" :key="t">{{ t }}</li></ul>
          <div class="charts-2"><ChartBox v-for="(c, i) in sigResult.charts" :key="i" :chart="c" tall /></div>
          <div class="charts-2">
            <div><h4>諧波</h4><table class="data"><tr><th>階次</th><th class="num">頻率</th><th class="num">相對基頻</th></tr><tr v-for="h in sigResult.results.harmonics" :key="h.order"><td>{{ h.order }}</td><td class="num">{{ h.frequency_hz }} Hz</td><td class="num">{{ h.level_dbc }} dBc</td></tr></table></div>
            <div><h4>主要頻譜峰值</h4><table class="data"><tr><th class="num">頻率</th><th class="num">幅值</th><th class="num">相對基頻</th></tr><tr v-for="p in sigResult.results.top_peaks" :key="p.frequency_hz"><td class="num">{{ p.frequency_hz }} Hz</td><td class="num">{{ p.amplitude }}</td><td class="num">{{ p.level_db_re_fund }} dB</td></tr></table></div>
          </div>
        </template>
      </div>
    </section>

    <!-- ============================== REVIEW ============================== -->
    <section v-show="tab==='review'">
      <h2 class="page-title">設計審查 DRC（結構化輸出）</h2>
      <p class="page-sub">像 IC Layout 的 DRC：數值與規則由程式判定；LLM 模式下再以 JSON Schema 約束模型輸出審查意見（Pydantic 驗證，失敗自動重試或退回規則結果）。</p>
      <div class="grid2">
        <div class="card">
          <h3>設計規格（JSON）</h3>
          <div class="subtabs">
            <button v-for="(lbl, t) in {closed_box:'密閉箱', vented_box:'低音反射箱', wpt:'無線充電', helmholtz:'亥姆霍茲'}" :key="t" :class="{active: reviewType===t}" @click="setReviewType(t)">{{ lbl }}</button>
          </div>
          <textarea v-model="reviewText" rows="14"></textarea>
          <div class="row" style="margin-top:8px">
            <label class="small"><input type="checkbox" v-model="reviewUseLlm" :disabled="mode!=='llm'"> 使用 LLM 產生審查意見{{ mode!=='llm' ? (isStatic ? '（線上展示版不提供，需在本機執行完整版）' : '（需設定 API 金鑰）') : '' }}</label>
            <span class="spacer"></span>
            <button class="btn" @click="runReview" :disabled="reviewBusy">{{ reviewBusy ? '審查中…' : '執行審查' }}</button>
          </div>
        </div>
        <div class="card">
          <h3>審查結果</h3>
          <div v-if="reviewError" class="error-box">{{ reviewError }}</div>
          <div v-if="!reviewResult && !reviewError" class="muted">選擇範例或貼上規格後按「執行審查」。</div>
          <template v-if="reviewResult">
            <div class="row"><span class="verdict" :class="reviewResult.verdict">{{ {pass:'PASS', warning:'WARNING', fail:'FAIL'}[reviewResult.verdict] }}</span><span>{{ reviewResult.summary }}</span></div>
            <div v-if="reviewResult.warning" class="warn-box small">{{ reviewResult.warning }}</div>
            <h4>規則檢查結果</h4>
            <table class="data"><tr><th>等級</th><th>規則</th><th>說明</th><th class="num">數值</th><th>限制</th></tr>
              <tr v-for="f in reviewResult.findings" :key="f.id"><td><span class="tag" :class="f.severity">{{ f.severity }}</span></td><td><strong>{{ f.title }}</strong><div class="small muted">{{ f.id }}</div></td><td class="small">{{ f.detail }}</td><td class="num">{{ f.value ?? '—' }}</td><td class="small">{{ f.limit ?? '—' }}</td></tr>
            </table>
            <template v-if="reviewResult.recommendations.length"><h4>建議</h4><ul style="padding-left:20px;margin:4px 0"><li v-for="r in reviewResult.recommendations" :key="r">{{ r }}</li></ul></template>
            <template v-if="reviewResult.missing_info.length"><h4>建議補充的資訊</h4><ul style="padding-left:20px;margin:4px 0" class="small"><li v-for="r in reviewResult.missing_info" :key="r">{{ r }}</li></ul></template>
            <template v-if="reviewResult.narrative">
              <h4>LLM 審查意見 <span class="tag blue">{{ reviewResult.structured_output_method }}</span></h4>
              <p>{{ reviewResult.narrative.summary }}</p>
              <table class="data" v-if="reviewResult.narrative.risks.length"><tr><th>規則</th><th>說明</th></tr><tr v-for="r in reviewResult.narrative.risks" :key="r.finding_id + r.explanation"><td><span class="tag" :class="r.severity">{{ r.finding_id }}</span></td><td class="small">{{ r.explanation }}</td></tr></table>
              <ul style="padding-left:20px"><li v-for="r in reviewResult.narrative.recommendations" :key="r.action"><strong>{{ r.action }}</strong>：{{ r.reason }} <span v-for="c in r.citations" :key="c" class="cite">{{ c }}</span></li></ul>
              <div class="small muted" v-if="reviewResult.narrative.questions_for_engineer.length">待確認：{{ reviewResult.narrative.questions_for_engineer.join('；') }}</div>
              <div class="small muted">信心：{{ reviewResult.narrative.confidence }}</div>
            </template>
            <details><summary>關鍵計算結果</summary><table class="data small"><tr v-for="r in keyRows(reviewResult.key_results)" :key="r.key"><td>{{ r.label }}</td><td class="num">{{ fmt(r.value) }}</td></tr></table></details>
            <ChartBox v-if="reviewResult.charts && reviewResult.charts.length" :chart="reviewResult.charts[0]" />
          </template>
        </div>
      </div>
    </section>

    <!-- ================================ KB ================================ -->
    <section v-show="tab==='kb'">
      <h2 class="page-title">知識庫與檢索</h2>
      <p class="page-sub">文件解析 → 依標題切片 → BM25（中文 bigram + 領域同義詞）＋ Dense（LSA 或 Embedding API）→ RRF 融合。</p>
      <div class="grid2">
        <div>
          <div class="card">
            <h3>文件（{{ docs.length }}）</h3>
            <table class="data small">
              <tr><th>標題</th><th class="num">片段</th><th></th></tr>
              <tr v-for="d in docs" :key="d.doc_id"><td><a href="#" @click.prevent="openDoc(d.doc_id)">{{ d.title }}</a><div class="muted">{{ d.source }}<span v-if="d.uploaded" class="tag blue" style="margin-left:6px">上傳</span></div></td><td class="num">{{ d.n_chunks }}</td><td><button v-if="d.uploaded && !isStatic" class="btn ghost sm" @click="removeDoc(d.doc_id)">移除</button></td></tr>
            </table>
            <div v-if="kbStats" class="small muted" style="margin-top:8px">切片：{{ kbStats.chunking }}（≤{{ kbStats.max_chars }} 字）｜Dense：{{ kbStats.dense }}｜向量索引：{{ kbStats.vector_backend }}｜詞彙量 {{ kbStats.vocabulary }}｜建索引 {{ kbStats.build_ms }} ms</div>
          </div>
          <div class="card">
            <h3>上傳文件到知識庫</h3>
            <div v-if="isStatic" class="info-box small">瀏覽器展示版不支援上傳；本機執行完整版即可上傳 PDF / DOCX / Markdown / TXT。</div>
            <div v-else class="drop" :class="{over: dragOver}" @dragover.prevent="dragOver=true" @dragleave="dragOver=false" @drop.prevent="onDrop">
              拖放檔案到這裡，或 <label style="color:var(--accent);cursor:pointer">選擇檔案<input type="file" accept=".pdf,.docx,.md,.markdown,.txt" style="display:none" @change="doUpload($event.target.files[0])"></label>
              <div class="small">支援 PDF、DOCX、Markdown、TXT（UTF-8 / Big5），上限 10 MB；範例：samples/upload_demo_design_review.pdf</div>
            </div>
            <div v-if="uploadBusy" class="small muted">解析與建立索引中…</div>
            <div v-if="uploadMsg" class="info-box small">{{ uploadMsg }}</div>
            <div v-if="uploadErr" class="error-box small">{{ uploadErr }}</div>
          </div>
        </div>
        <div>
          <div class="card">
            <h3>檢索比較器</h3>
            <div class="row">
              <input class="input" style="flex:1" v-model="searchQuery" @keydown.enter="runCompare" placeholder="輸入查詢">
              <label class="small"><input type="checkbox" v-model="searchSyn"> 同義詞擴充</label>
              <button class="btn" @click="runCompare" :disabled="cmpBusy">比較</button>
            </div>
            <div v-if="isStatic" class="small muted" style="margin-top:6px">瀏覽器展示版只提供 BM25；完整版會並排比較 BM25 / Dense / Hybrid。</div>
            <div class="cmp" v-if="cmp" style="margin-top:10px" :style="{gridTemplateColumns: 'repeat(' + cmp.length + ', 1fr)'}">
              <div v-for="col in cmp" :key="col.mode">
                <div><strong>{{ modeName(col.mode) }}</strong> <span class="small muted" v-if="col.latency !== undefined">{{ col.latency }} ms</span></div>
                <ol><li v-for="h in col.hits" :key="h.chunk_id"><strong>{{ h.section }}</strong><div class="small muted">{{ h.doc_title }} · {{ h.score }}</div></li></ol>
              </div>
            </div>
          </div>
          <div class="card" v-if="docDetail">
            <h3>{{ docDetail.title }}</h3>
            <div class="small muted" style="margin-bottom:8px">{{ docDetail.chunks.length }} 個片段（chunk）</div>
            <div class="doc-view">
              <div v-for="c in docDetail.chunks" :key="c.chunk_id" class="chunk"><div class="cid">{{ c.chunk_id }} · {{ c.section }}</div>{{ c.text }}</div>
            </div>
          </div>
        </div>
      </div>
    </section>

    <!-- =============================== EVAL =============================== -->
    <section v-show="tab==='eval'">
      <h2 class="page-title">檢索品質評估與迭代</h2>
      <p class="page-sub">以人工撰寫的問題集（dev 30 題、test 20 題、跨語言/口語 hard 30 題）比較切片方式、同義詞與檢索方法；指令：<code>python -m eval.run_eval</code></p>
      <div v-if="evalError" class="error-box">{{ evalError }}</div>
      <div class="card" v-if="evalData">
        <h3>檢索實驗（產生時間 {{ evalData.generated_at }}）</h3>
        <div style="overflow:auto">
          <table class="data">
            <tr><th>實驗</th><th>設定</th><th class="num">dev Hit@1</th><th class="num">dev Section@1</th><th class="num">test Hit@1</th><th class="num">test Section@1</th><th class="num">hard Hit@1</th><th class="num">hard MRR</th><th class="num">hard Section@1</th></tr>
            <tr v-for="e in evalData.experiments" :key="e.id"><td><strong>{{ e.id }}</strong></td><td>{{ e.name }}</td><td class="num">{{ f2(e.dev['hit@1']) }}</td><td class="num">{{ f2(e.dev['section@1']) }}</td><td class="num">{{ f2(e.test['hit@1']) }}</td><td class="num">{{ f2(e.test['section@1']) }}</td><td class="num">{{ f2(e.hard['hit@1']) }}</td><td class="num">{{ f2(e.hard.mrr) }}</td><td class="num">{{ f2(e.hard['section@1']) }}</td></tr>
          </table>
        </div>
        <ul class="small" style="padding-left:20px;margin-top:10px">
          <li><strong>Hit@1</strong>：第一筆結果來自正確文件的比例；<strong>Section@1</strong>：第一筆結果就是正確章節的比例（更嚴格，固定長度切片沒有章節名稱所以不計）。</li>
          <li>在這個小型知識庫上，文件層級的命中率接近飽和；差異主要出現在章節層級與跨語言、口語查詢。</li>
          <li>同義詞 v1 讓 hard 集的章節精準度上升，但「失真」被擴充成 THD 造成誤判；v2 依錯誤分析移除泛用詞並降低權重。test 集有一題因同義詞而退步，代表同義詞表需要持續以錯誤分析維護。</li>
          <li>誠實說明：題目由作者撰寫、規模小；hard 集曾用於 v2 的錯誤分析，所以 v2 在 hard 集的數字偏樂觀，test 集沒有參與調整。這些數字適合做回歸測試與相對比較，不代表真實場景表現。</li>
        </ul>
      </div>
      <div class="card" v-if="evalData">
        <h3>離線工具路由（{{ evalData.routing.n }} 題）</h3>
        <div class="grid-auto">
          <div class="kpi"><div class="label">工具選擇正確率</div><div class="value">{{ pct(evalData.routing.tool_accuracy) }}</div></div>
          <div class="kpi"><div class="label">參數抽取完全正確率</div><div class="value">{{ pct(evalData.routing.exact_args_accuracy) }}</div></div>
        </div>
        <p class="small muted">離線模式以正規表示式抽取參數（單位自動換算，例如 mΩ、µH、cc、公升）。LLM 模式改由模型透過 function calling 抽取參數。</p>
      </div>
      <div class="card" v-if="evalData">
        <h3>未命中第一名的查詢（錯誤分析）</h3>
        <details v-for="e in evalData.experiments" :key="e.id"><summary>{{ e.id }} {{ e.name }}：{{ e.dev.misses.length + e.test.misses.length + e.hard.misses.length }} 題</summary>
          <table class="data small"><tr><th>題號</th><th>查詢</th><th class="num">正確排名</th><th>第一名</th></tr>
            <tr v-for="m in [...e.dev.misses, ...e.test.misses, ...e.hard.misses]" :key="m.id"><td>{{ m.id }}</td><td>{{ m.q }}</td><td class="num">{{ m.rank ?? '未命中' }}</td><td>{{ m.top1 }}</td></tr>
          </table>
        </details>
      </div>
    </section>

    <!-- =============================== ABOUT =============================== -->
    <section v-show="tab==='about'">
      <h2 class="page-title">系統架構</h2>
      <p class="page-sub">把物理模型、RAG 知識庫與 LLM 對話整合成一站式的工程設計工具。</p>
      <div class="card arch">
        <svg viewBox="0 0 1000 430" xmlns="http://www.w3.org/2000/svg" font-family="Segoe UI, Microsoft JhengHei, sans-serif">
          <defs><marker id="ar" markerWidth="10" markerHeight="10" refX="9" refY="3" orient="auto"><path d="M0,0 L9,3 L0,6 z" fill="#64748b"/></marker></defs>
          <rect x="20" y="170" width="150" height="80" rx="10" fill="#eef4ff" stroke="#2554c7"/><text x="95" y="203" text-anchor="middle" font-size="15" font-weight="700" fill="#1e3a8a">Web SPA</text><text x="95" y="225" text-anchor="middle" font-size="12" fill="#334155">Vue 3 · Chart.js</text>
          <line x1="170" y1="210" x2="230" y2="210" stroke="#64748b" stroke-width="2" marker-end="url(#ar)"/><text x="200" y="200" text-anchor="middle" font-size="11" fill="#64748b">SSE</text>
          <rect x="235" y="150" width="170" height="120" rx="10" fill="#e6f4f2" stroke="#0f766e"/><text x="320" y="182" text-anchor="middle" font-size="15" font-weight="700" fill="#0b5953">FastAPI</text><text x="320" y="204" text-anchor="middle" font-size="12" fill="#334155">REST + SSE 串流</text><text x="320" y="224" text-anchor="middle" font-size="12" fill="#334155">CSV 上傳（pandas）</text><text x="320" y="244" text-anchor="middle" font-size="12" fill="#334155">文件上傳 / 評估 API</text>
          <line x1="405" y1="210" x2="465" y2="210" stroke="#64748b" stroke-width="2" marker-end="url(#ar)"/>
          <rect x="470" y="135" width="190" height="150" rx="10" fill="#fff7ed" stroke="#c2410c"/><text x="565" y="166" text-anchor="middle" font-size="15" font-weight="700" fill="#9a3412">Agent</text><text x="565" y="188" text-anchor="middle" font-size="12" fill="#334155">System Prompt + Few-shot</text><text x="565" y="208" text-anchor="middle" font-size="12" fill="#334155">Tool loop（最多 4 步）</text><text x="565" y="228" text-anchor="middle" font-size="12" fill="#334155">Token 預算 · 引用驗證</text><text x="565" y="248" text-anchor="middle" font-size="12" fill="#334155">失敗 → 離線模式</text><text x="565" y="268" text-anchor="middle" font-size="12" fill="#334155">JSON Schema 結構化輸出</text>
          <line x1="660" y1="170" x2="725" y2="80" stroke="#64748b" stroke-width="2" marker-end="url(#ar)"/>
          <line x1="660" y1="210" x2="725" y2="215" stroke="#64748b" stroke-width="2" marker-end="url(#ar)"/>
          <line x1="660" y1="250" x2="725" y2="345" stroke="#64748b" stroke-width="2" marker-end="url(#ar)"/>
          <rect x="730" y="20" width="250" height="110" rx="10" fill="#f5f3ff" stroke="#7c3aed"/><text x="855" y="48" text-anchor="middle" font-size="14" font-weight="700" fill="#5b21b6">LLM Providers</text><text x="855" y="70" text-anchor="middle" font-size="12" fill="#334155">OpenAI 相容：OpenAI / Azure v1</text><text x="855" y="88" text-anchor="middle" font-size="12" fill="#334155">Groq / Ollama / vLLM（地端）</text><text x="855" y="106" text-anchor="middle" font-size="12" fill="#334155">Anthropic Messages API</text>
          <rect x="730" y="155" width="250" height="120" rx="10" fill="#e6f4f2" stroke="#0f766e"/><text x="855" y="182" text-anchor="middle" font-size="14" font-weight="700" fill="#0b5953">RAG 知識庫</text><text x="855" y="204" text-anchor="middle" font-size="12" fill="#334155">PDF / DOCX / MD 解析 → 標題切片</text><text x="855" y="222" text-anchor="middle" font-size="12" fill="#334155">BM25（bigram + 同義詞）</text><text x="855" y="240" text-anchor="middle" font-size="12" fill="#334155">LSA / Embedding（NumPy / FAISS）</text><text x="855" y="258" text-anchor="middle" font-size="12" fill="#334155">RRF 融合 · Hit@k / MRR 評估</text>
          <rect x="730" y="300" width="250" height="110" rx="10" fill="#eef4ff" stroke="#2554c7"/><text x="855" y="327" text-anchor="middle" font-size="14" font-weight="700" fill="#1e3a8a">工程計算工具</text><text x="855" y="349" text-anchor="middle" font-size="12" fill="#334155">密閉箱 / 低音反射箱 / 亥姆霍茲</text><text x="855" y="367" text-anchor="middle" font-size="12" fill="#334155">無線充電鏈路（SS 補償）</text><text x="855" y="385" text-anchor="middle" font-size="12" fill="#334155">頻響 Limit · FFT/THD · DRC</text>
          <text x="95" y="290" text-anchor="middle" font-size="11.5" fill="#64748b">瀏覽器版：engine.js</text><text x="95" y="306" text-anchor="middle" font-size="11.5" fill="#64748b">（與 Python 結果做 parity 測試）</text>
        </svg>
      </div>
      <div class="grid2">
        <div class="card">
          <h3>設計重點</h3>
          <ul style="padding-left:20px">
            <li><strong>數值交給程式、語言交給 LLM</strong>：所有計算都走 function calling，LLM 只負責抽參數與解釋，避免心算錯誤。</li>
            <li><strong>每個答案都有出處</strong>：回答中的 [n] 對應知識庫片段，並驗證引用編號是否存在。</li>
            <li><strong>供應商中立</strong>：同一套程式支援 OpenAI / Azure / Groq / Ollama 與 Anthropic；機密資料可改用地端模型。</li>
            <li><strong>一定能展示</strong>：沒有 API 金鑰時自動進入離線模式；GitHub Pages 版完全在瀏覽器執行。</li>
            <li><strong>可量測的檢索品質</strong>：以問題集評估 Hit@k / MRR / Section@1，並記錄每次調整的效果。</li>
          </ul>
        </div>
        <div class="card">
          <h3>技術棧</h3>
          <ul style="padding-left:20px">
            <li>後端：Python 3.11 · FastAPI · Pydantic · NumPy · pandas · httpx（async）</li>
            <li>RAG：自製 BM25 / LSA / RRF；可選 FAISS、embedding API；pypdf 解析 PDF</li>
            <li>LLM：OpenAI 相容 Chat Completions、Anthropic Messages（串流、tool use、結構化輸出）</li>
            <li>前端：Vue 3（無建置步驟）· Chart.js · 原生 SVG</li>
            <li>品質：pytest（含 mock LLM 串流與 JS/Python parity 測試）· GitHub Actions · Docker</li>
          </ul>
          <div class="footer-note">版本 {{ cfg.version }}｜示範知識庫為原創整理筆記，非任何公司內部資料；量測資料為合成資料。</div>
        </div>
      </div>
    </section>
  </main>
</div>`,
  };

  createApp(App).mount('#app');
})();

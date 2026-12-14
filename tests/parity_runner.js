// Reads a JSON job from stdin, runs the browser engine in Node, prints results.
const E = require('../web/engine.js');
let raw = '';
process.stdin.on('data', (d) => { raw += d; });
process.stdin.on('end', () => {
  const job = JSON.parse(raw);
  const eng = new E.Engine(job.lexicon, job.chunks);
  const out = {
    tokens: job.texts.map((t) => eng.tokenize(t)),
    expand: job.texts.map((t) => eng.expandQuery(t)),
    search: job.queries.map((q) => eng.search(q, 5).map((h) => [h.chunk_id, h.scores.bm25])),
    route: job.routes.map((q) => { const r = eng.route(q); return { tool: r.tool, arguments: r.arguments, missing: r.missing }; }),
    offline: job.routes.map((q) => { const r = eng.answerOffline(q); return { tool: r.tool, citations: r.citations.map((c) => c.chunk_id), n_lines: r.answer.split('\n').length }; }),
    tools: job.tools.map((t) => E.TOOLS[t.name](t.args)),
    fr: E.fr_limit_check(job.fr),
    signal: E.analyze_signal(job.signal),
    review: job.reviews.map((s) => E.design_review(s)),
  };
  process.stdout.write(JSON.stringify(out));
});

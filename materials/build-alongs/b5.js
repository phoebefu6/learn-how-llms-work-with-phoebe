//== Step 1 · split one vector across heads
const ids = HLW.encode("the river bank and the city bank"), run = HLW.forward(ids);
const tok = ids.map(i => HLW.vocab[i].trim());
print(tok.length, "tokens;", HLW.cfg.d, "numbers per token, split into", HLW.cfg.heads, "heads of", HLW.cfg.d / HLW.cfg.heads);
run.layers.forEach((heads, l) => heads.forEach((h, n) => {
  const row = h.att[ids.length - 1], best = row.indexOf(Math.max(...row));
  print("L" + (l + 1) + " H" + (n + 1), "last 'bank' looks hardest at", ("'" + tok[best] + "' #" + (best + 1)).padEnd(12), row[best].toFixed(3));
}));
//== Step 2 · what each head does over 40 unseen passages
const pronoun = new Set([" he", " she", " i", " they", " we", " it", " you", " him", " them", " me", " who"]), article = new Set([" the", " a", " an", " his", " her", " my", " their", " your", " its", " this", " that"]);
const far = {}, pro = {}, art = {}; let rows = 0, even = 0, evenA = 0;
for (const w of HLW.passages) {
  const o = HLW.forward(w), isP = w.map(i => pronoun.has(HLW.vocab[i])), isA = w.map(i => article.has(HLW.vocab[i]));
  o.layers.forEach((heads, l) => heads.forEach((h, n) => { const key = "L" + (l + 1) + " H" + (n + 1);
    for (let t = 1; t < w.length; t++) for (let u = 0; u <= t; u++) {
      far[key] = (far[key] || 0) + h.att[t][u] * (t - u);
      if (isP[u]) pro[key] = (pro[key] || 0) + h.att[t][u];
      if (isA[u]) art[key] = (art[key] || 0) + h.att[t][u];
    } }));
  for (let t = 1; t < w.length; t++) { rows++; for (let u = 0; u <= t; u++) { if (isP[u]) even += 1 / (t + 1); if (isA[u]) evenA += 1 / (t + 1); } }
}
print("head    tokens back    on pronouns    on little words like 'the'");
for (const k in far) print(k, (far[k] / rows).toFixed(1).padStart(12), (pro[k] / rows).toFixed(2).padStart(14), (art[k] / rows).toFixed(2).padStart(14));
print("if it looked evenly", (even / rows).toFixed(2).padStart(13), (evenA / rows).toFixed(2).padStart(14));
//== Step 3 · without positions, order disappears
const a = HLW.encode("dog bites man"), b = HLW.encode("man bites dog");
const last = (x, o) => HLW.forward(x.concat(HLW.encode(".")), o).probs[x.length];
const gap = o => { const p = last(a, o), q = last(b, o); return p.reduce((s, v, i) => s + Math.abs(v - q[i]), 0) / 2; };
print("tokens:", a.length, b.length);
print("difference between the two predictions, positions on: ", gap({}).toFixed(4));
print("difference between the two predictions, positions off:", gap({ positions: false, mask: false }).toFixed(4));
//== Step 4 · sinusoids and rotation
const pe = (pos, d) => Array.from({ length: d }, (_, i) => { const w = pos / 10000 ** (2 * Math.floor(i / 2) / d); return i % 2 ? Math.cos(w) : Math.sin(w); });
for (const p of [0, 1, 2]) print("position", p, "[" + pe(p, 4).map(v => v.toFixed(3)).join(", ") + "]");
const turn = ([x, y], angle) => [x * Math.cos(angle) - y * Math.sin(angle), x * Math.sin(angle) + y * Math.cos(angle)];
const q = [1, 2], k = [2, 1], dot = (u, v) => u[0] * v[0] + u[1] * v[1];
for (const [m, n] of [[5, 3], [50, 48], [5, 1]]) print("query at", m, " key at", n, " score", dot(turn(q, m * 0.3), turn(k, n * 0.3)).toFixed(4));
//== Step 5 · hunt for an induction head
function mulberry(seed) { return () => { seed = (seed + 0x6D2B79F5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
const r = mulberry(5), N = 20, sums = {}; let first = 0, second = 0;
for (let n = 0; n < 10; n++) {
  const half = Array.from({ length: N }, () => 100 + Math.floor(r() * 1500)), out = HLW.forward(half.concat(half));
  out.layers.forEach((hs, l) => hs.forEach((h, i) => { for (let t = N; t < 2 * N - 1; t++) { const key = "L" + (l + 1) + " H" + (i + 1); sums[key] = (sums[key] || 0) + h.att[t][t - N + 1] / (10 * (N - 1)); } }));
  first += out.loss.slice(0, N - 1).reduce((a, b) => a + b, 0) / (10 * (N - 1)); second += out.loss.slice(N).reduce((a, b) => a + b, 0) / (10 * (N - 1));
}
for (const k in sums) print(k, "attention on the token after the earlier copy:", sums[k].toFixed(3));
print("loss, first pass", first.toFixed(2), "  loss, second pass", second.toFixed(2));

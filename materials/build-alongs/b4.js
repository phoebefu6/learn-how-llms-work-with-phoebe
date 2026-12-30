//== Step 1 · queries, keys and values for four tokens
const tok = ["the", "claim", "is", "open"];
const Q = [[1, 0, 0, 1], [0, 1, 1, 0], [0, 2, 0, 1], [1, 2, 0, 1]];
const K = [[1, 0, 1, 0], [0, 2, 0, 1], [1, 0, 0, 1], [0, 1, 1, 0]];
const V = [[1, 0], [0, 4], [2, 0], [0, 2]];
const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
const score = Q.map(q => K.map(k => dot(q, k)));
print("rows ask, columns answer");
score.forEach((r, i) => print(tok[i].padEnd(6), r.map(v => String(v).padStart(4)).join("")));
//== Step 2 · divide by the square root of 4
const scaled = score.map(r => r.map(v => v / Math.sqrt(4)));
scaled.forEach((r, i) => print(tok[i].padEnd(6), r.map(v => v.toFixed(1).padStart(5)).join("")));
//== Step 3 · block the future, then softmax each row
const softmax = z => { const e = z.map(Math.exp), s = e.reduce((a, b) => a + b, 0); return e.map(v => v / s); };
const A = scaled.map((r, i) => softmax(r.map((v, j) => (j > i ? -Infinity : v))));
A.forEach((r, i) => print(tok[i].padEnd(6), r.map(v => v.toFixed(3).padStart(7)).join(""), "  sum", r.reduce((a, b) => a + b).toFixed(1)));
//== Step 4 · mix the values
const out = A.map(r => V[0].map((_, d) => r.reduce((s, w, j) => s + w * V[j][d], 0)));
out.forEach((v, i) => print(tok[i].padEnd(6), "[" + v.map(x => x.toFixed(3)).join(", ") + "]"));
//== Step 5 · why the square root
function gauss(seed) {                 // seeded, so your run matches the page
  const r = () => { seed = (seed + 0x6D2B79F5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  return () => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());
}
const g = gauss(4), vec = d => Array.from({ length: d }, g);
print("  d   variance of q.k   top weight of 8, raw   divided by sqrt(d)");
for (const d of [4, 16, 64, 256]) {
  let sq = 0, raw = 0, div = 0; const N = 2000;
  for (let n = 0; n < N; n++) {
    const q = vec(d), s = Array.from({ length: 8 }, () => dot(q, vec(d)));
    sq += s[0] ** 2; raw += Math.max(...softmax(s)); div += Math.max(...softmax(s.map(v => v / Math.sqrt(d))));
  }
  print(String(d).padStart(3), (sq / N).toFixed(1).padStart(13), (raw / N).toFixed(3).padStart(20), (div / N).toFixed(3).padStart(20));
}

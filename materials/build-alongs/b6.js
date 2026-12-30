//== Step 1 · the residual stream only ever adds
const add = (a, b) => a.map((v, i) => v + b[i]);
const start = [1, 0, 2, 1];                 // embedding plus position
const fromAttention = [0, 3, -1, 0];        // what the heads wrote
const fromMLP = [2, 0, 0, -1];              // what the MLP wrote
const afterAttention = add(start, fromAttention);
const afterBlock = add(afterAttention, fromMLP);
print("after attention", JSON.stringify(afterAttention));
print("after the block", JSON.stringify(afterBlock));
//== Step 2 · layer norm by hand
function layernorm(x) {
  const mean = x.reduce((a, b) => a + b) / x.length;
  const variance = x.reduce((a, b) => a + (b - mean) ** 2, 0) / x.length;
  print("mean", mean, " variance", variance, " spread", Math.sqrt(variance).toFixed(3));
  return x.map(v => (v - mean) / Math.sqrt(variance));
}
print(layernorm([1, 3, 1, 3]).join(", "));
print(layernorm([10, 30, 10, 30]).join(", "));
//== Step 3 · the MLP: widen, cut the negatives, narrow
const up = [[1, 0], [0, 1], [1, -1], [-1, 1]];     // 2 numbers in, 4 detectors
const down = [[1, 0, 2, 0], [0, 1, 0, 2]];         // 4 detectors, 2 numbers out
const mul = (M, x) => M.map(r => r.reduce((s, v, i) => s + v * x[i], 0));
for (const x of [[3, 1], [1, 3], [2, 2]]) {
  const wide = mul(up, x), cut = wide.map(v => Math.max(0, v));
  print(JSON.stringify(x), "-> wide", JSON.stringify(wide), "-> cut", JSON.stringify(cut), "-> out", JSON.stringify(mul(down, cut)));
}
//== Step 4 · count GPT-2 small
function gpt2(d, layers, vocab, ctx) {
  const part = {
    "token table": vocab * d,
    "position table": ctx * d,
    "attention, per layer": (d * 3 * d + 3 * d) + (d * d + d),
    "MLP, per layer": (d * 4 * d + 4 * d) + (4 * d * d + d),
    "norms, per layer": 2 * 2 * d,
    "final norm": 2 * d,
  };
  let total = 0;
  for (const k in part) {
    const n = part[k] * (k.includes("per layer") ? layers : 1);
    total += n; print(k.padEnd(22), part[k].toLocaleString("en-US").padStart(12), k.includes("per layer") ? " x " + layers + " = " + n.toLocaleString("en-US") : "");
  }
  print("total".padEnd(22), total.toLocaleString("en-US").padStart(12));
}
gpt2(768, 12, 50257, 1024);
//== Step 5 · count the bench model, from its real tables
let total = 0;
for (const name in HLW.weights) {
  const w = HLW.weights[name], n = w.length * (w[0].length || 1);
  total += n; if (!name.includes("blocks.1")) print(name.padEnd(24), String(n).padStart(8));
}
print("total, both blocks".padEnd(24), String(total).padStart(8));

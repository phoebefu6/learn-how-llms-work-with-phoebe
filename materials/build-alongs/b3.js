//== Step 1 · look a token up
const vocab = ["claim", "policy", "river", "bank"];
const E = [            // one row per token: [paperwork, water]
  [2, 0],              // claim
  [2, 1],              // policy
  [0, 2],              // river
  [1, 2],              // bank
];
const look = w => E[vocab.indexOf(w)];
print("claim ->", JSON.stringify(look("claim")));
print("bank  ->", JSON.stringify(look("bank")));
//== Step 2 · measure closeness with a dot product
const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
for (const a of vocab) print(a.padEnd(7), vocab.map(b => (b + " " + dot(look(a), look(b))).padEnd(10)).join(" "));
//== Step 3 · from a vector back to scores
const state = [2, 0.5];                       // where the model ended up after reading
const logits = E.map(row => dot(row, state)); // one score per token: the unembedding
vocab.forEach((w, i) => print(w.padEnd(7), "logit", logits[i]));
//== Step 4 · softmax turns scores into odds
function softmax(z) { const e = z.map(Math.exp), s = e.reduce((a, b) => a + b, 0); return e.map(v => v / s); }
const p = softmax(logits);
vocab.forEach((w, i) => print(w.padEnd(7), "e^" + logits[i] + " =", Math.exp(logits[i]).toFixed(2).padStart(7), "  p", p[i].toFixed(3)));
print("sum", p.reduce((a, b) => a + b, 0).toFixed(3), "  add 100 to every logit, p(policy) is still", softmax(logits.map(v => v + 100))[1].toFixed(3));
//== Step 5 · the same moves in a trained model
print("table:", HLW.weights["tok.weight"].length, "rows of", HLW.cfg.d, "numbers");
for (const w of ["river", "bank", "morning", "father", "tom", "two", "happy", "monday"]) {
  const n = HLW.near(w, 5);
  print(w.padEnd(8), n ? n.map(x => x.token.trim() + " " + x.cos.toFixed(2)).join("  ") : "is split into " + HLW.encode(w).length + " tokens, so it has no single row");
}
const row = w => HLW.weights["tok.weight"][HLW.encode(w)[0]];
for (const [a, b] of [["bank", "river"], ["bank", "money"], ["river", "two"]]) print("cosine", a, b, HLW.cosine(row(a), row(b)).toFixed(2));

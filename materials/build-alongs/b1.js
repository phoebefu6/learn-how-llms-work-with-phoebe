//== Step 1 · count which word follows which
const text = "the claim is open . the claim is closed . the policy is open . the clause is new .";
const words = text.split(" ");
const count = {};
for (let i = 0; i + 1 < words.length; i++) {
  const now = words[i], next = words[i + 1];
  count[now] = count[now] || {};
  count[now][next] = (count[now][next] || 0) + 1;
}
print("words:", words.length, " pairs:", words.length - 1);
for (const w in count) print(w.padEnd(8), JSON.stringify(count[w]));
//== Step 2 · turn counts into probabilities
function probs(word) {
  const row = count[word] || {}, total = Object.values(row).reduce((a, b) => a + b, 0);
  return Object.fromEntries(Object.entries(row).map(([w, n]) => [w, n / total]));
}
print("after 'the':", JSON.stringify(probs("the")));
print("after 'is': ", JSON.stringify(probs("is")));
//== Step 3 · score a sentence with cross-entropy
function score(sentence) {
  const s = sentence.split(" ");
  let total = 0;
  for (let i = 0; i + 1 < s.length; i++) {
    const p = (probs(s[i])[s[i + 1]]) || 0;
    const loss = -Math.log(p);
    total += loss;
    print("  " + (s[i] + " -> " + s[i + 1]).padEnd(18), "p", p.toFixed(2), " loss", loss.toFixed(3));
  }
  print("average loss", (total / (s.length - 1)).toFixed(3));
}
score("the claim is open .");
score("the clause is closed .");
score("the policy is paid .");
//== Step 4 · bend the odds with temperature
function heat(p, T) {
  const e = Object.entries(p).map(([w, v]) => [w, Math.exp(Math.log(v) / T)]);
  const sum = e.reduce((a, x) => a + x[1], 0);
  return e.map(([w, v]) => w + " " + (v / sum).toFixed(3)).join("   ");
}
for (const T of [0.2, 0.5, 1, 2]) print("T =", String(T).padEnd(4), heat(probs("the"), T));
//== Step 5 · let the table write
function mulberry(seed) {               // a small seeded random source, so your run matches the page
  return () => { seed = (seed + 0x6D2B79F5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
function write(rand) {
  let w = "the", out = [w];
  while (w !== "." && out.length < 12) {
    let r = rand(), next;
    for (const [v, p] of Object.entries(probs(w))) { next = v; r -= p; if (r < 0) break; }
    out.push(w = next);
  }
  return out.join(" ");
}
const rand = mulberry(8), made = {};
for (let i = 0; i < 1000; i++) { const s = write(rand); made[s] = (made[s] || 0) + 1; }
for (const [s, n] of Object.entries(made).sort((a, b) => b[1] - a[1]))
  print(String(n).padStart(4), s, text.includes(s) ? "" : "   <- never in the text");

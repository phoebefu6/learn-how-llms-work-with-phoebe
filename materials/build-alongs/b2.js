//== Step 1 · start from single characters
const text = "the mole had been working very hard all the morning, spring-cleaning his little home. first with brooms, then with dusters; then on ladders and steps and chairs, with a brush and a pail of whitewash; till he had dust in his throat and eyes, and splashes of whitewash all over his black fur, and an aching back and weary arms.";
let pieces = (" " + text).match(/ ?[a-z]+|[^ a-z]/g).map(w => w.split(""));
const size = () => pieces.reduce((n, w) => n + w.length, 0);
print("chunks:", pieces.length, " pieces:", size(), " different characters:", new Set(pieces.flat()).size);
print(pieces.slice(0, 4).map(w => w.join("|")).join("   "));
//== Step 2 · count neighbouring pairs
function pairs(ps) {
  const c = {};
  for (const w of ps) for (let i = 0; i + 1 < w.length; i++) { const k = w[i] + "+" + w[i + 1]; c[k] = (c[k] || 0) + 1; }
  return Object.entries(c).sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1));   // ties: alphabetical
}
pairs(pieces).slice(0, 6).forEach(([p, n]) => print(JSON.stringify(p), n));
//== Step 3 · fuse the winner, and repeat
function fuse(w, a, b) {
  const out = [];
  for (let i = 0; i < w.length; i++) {
    if (w[i] === a && w[i + 1] === b) { out.push(a + b); i++; } else out.push(w[i]);
  }
  return out;
}
const merges = [];
for (let step = 1; step <= 30; step++) {
  const [best, n] = pairs(pieces)[0], [a, b] = best.split("+");
  merges.push([a, b]); pieces = pieces.map(w => fuse(w, a, b));
  if (step <= 12 || step === 30) print("merge", String(step).padStart(2), JSON.stringify(a + b).padEnd(9), "seen", n, "times, pieces left", size());
}
//== Step 4 · encode words the text never contained
function encode(word) { let w = (" " + word).split(""); for (const [a, b] of merges) w = fuse(w, a, b); return w; }
for (const w of ["with", "then", "washing", "claim", "bandaid"]) print(w.padEnd(9), encode(w).join("|"), " ", encode(w).length, "tokens");
print("decode:", encode("washing").join("").trim());
//== Step 5 · the bench tokenizer, 2,000 merges later
for (const t of ["the morning was cold", "temporary accommodation", "clause 14.3", "reimbursement", "for i in range(10): print(i)"]) {
  const ids = HLW.encode(t);
  print(t.padEnd(29), ids.map(i => HLW.vocab[i]).join("|"), " ", ids.length, "tokens");
}
print("merges:", HLW.merges.length, " first five:", HLW.merges.slice(0, 5).map(m => JSON.stringify(m.join(""))).join(" "));
//== Step 6 · why other scripts start further back
for (const t of ["your policy covers this", "您的保单涵盖此项"])   // the same sentence in Chinese
  print(t, " characters", [...t].length, " bytes", new TextEncoder().encode(t).length);

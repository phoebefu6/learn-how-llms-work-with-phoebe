//== Step 1 · one training example, six small nudges
const softmax = z => { const e = z.map(Math.exp), s = e.reduce((a, b) => a + b, 0); return e.map(v => v / s); };
const word = ["claim", "policy", "river", "bank"];
let logits = [4, 4.5, 1, 3];            // the scores from session 3
const truth = 0, rate = 1;              // the text went on with "claim"
for (let step = 0; step < 6; step++) {
  const p = softmax(logits);
  print("nudge", step, " odds", word.map((w, i) => w + " " + p[i].toFixed(3)).join("  "), "  loss", (-Math.log(p[truth])).toFixed(3));
  logits = logits.map((v, i) => v - rate * (p[i] - (i === truth ? 1 : 0)));   // down by the odds, the true one up
}
//== Step 2 · the bench model's own training curve
const curve = [[0, 7.6472, 7.6438], [500, 4.5842, 4.6574], [1000, 4.2996, 4.4268], [2000, 4.1593, 4.2837], [4000, 4.0128, 4.1791], [8000, 3.9047, 4.0979], [12000, 3.8401, 4.0468]];   // step, loss on training text, loss on unseen text
print("guessing evenly among 2048 tokens:", Math.log(2048).toFixed(3));
print("  step   training   unseen   feels like choosing among");
for (const [s, a, b] of curve) print(String(s).padStart(6), a.toFixed(3).padStart(10), b.toFixed(3).padStart(8), Math.exp(b).toFixed(0).padStart(12));
//== Step 3 · five sizes, same text, same 3,000 steps
const size = [[8, 18592, 5.1652, 5.209], [16, 40256, 4.8062, 4.8803], [32, 92800, 4.3921, 4.5139], [64, 234752, 4.037, 4.1854], [128, 666112, 3.7635, 3.988]];   // width, numbers, training, unseen
print("width   numbers   training   unseen   change");
size.forEach(([d, n, a, b], i) => print(String(d).padStart(5), n.toLocaleString("en-US").padStart(9), a.toFixed(3).padStart(10), b.toFixed(3).padStart(8), i ? (b - size[i - 1][3]).toFixed(3).padStart(8) : ""));
//== Step 4 · one size, three amounts of text, 6,000 steps
const text = [
  { share: "1%", tokens: 24129, curve: [[0, 7.6504, 7.6438], [500, 1.7765, 7.6549], [1000, 0.5609, 11.5175], [2000, 0.3015, 15.1642], [4000, 0.1708, 18.2594], [6000, 0.1297, 18.7847]] },
  { share: "10%", tokens: 241292, curve: [[0, 7.6499, 7.6438], [500, 4.5, 4.8214], [1000, 4.0646, 4.7607], [2000, 3.736, 4.878], [4000, 3.3793, 5.1269], [6000, 3.2418, 5.2383]] },
  { share: "100%", tokens: 2412928, curve: [[0, 7.6472, 7.6438], [500, 4.5726, 4.6577], [1000, 4.3011, 4.4269], [2000, 4.148, 4.2815], [4000, 3.9772, 4.1522], [6000, 3.9215, 4.1011]] }
];
for (const t of text) {
  print(t.share, "of the text,", t.tokens.toLocaleString("en-US"), "tokens");
  for (const [s, a, b] of t.curve) print("  step", String(s).padStart(5), "  training", a.toFixed(3).padStart(6), "  unseen", b.toFixed(3).padStart(6), "  gap", (b - a).toFixed(3).padStart(6));
}
//== Step 5 · how much text per number
const models = [["Gopher, 280 billion", 300e9, 280e9], ["Chinchilla, 70 billion", 1.4e12, 70e9], ["our bench", 2412928, 234752]];
for (const [name, tokens, numbers] of models) print(name.padEnd(24), (tokens / numbers).toFixed(1).padStart(6), "tokens of text per trained number");
const seen = 12000 * 64 * 64;           // steps x texts per step x tokens per text
print("bench: tokens processed", seen.toLocaleString("en-US"), "=", (seen / 2412928).toFixed(1), "passes over the same text");

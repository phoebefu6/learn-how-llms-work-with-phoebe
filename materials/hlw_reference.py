"""How LLMs Work - corpus, tokenizer, tiny model and the reference arithmetic behind the attention bench.

    python3 hlw_reference.py train  <corpus_dir> <work_dir>   # BPE + training (seeded, CPU), writes model.pt + bpe.json
    python3 hlw_reference.py export <work_dir> <assets_dir> <corpus_dir>   # int8 weights -> hlw-weights.js
    python3 hlw_reference.py canon  <assets_dir> <full.json> <summary.json>   # numpy float64 forward pass from the SHIPPED weights

Corpus: ten Project Gutenberg texts, public domain in the USA, chosen before training because the
word "bank" occurs in both senses (river edge, money house). IDs and names in BOOKS.
The canon step reads only the shipped file, so Python and the browser start from the same numbers.
"""
import base64, collections, hashlib, json, math, os, re, sys, time
import numpy as np

SEED = 20261230
BOOKS = [("willows", 289), ("threemen", 308), ("huck", 76), ("mississippi", 245), ("sawyer", 74),
         ("sherlock", 1661), ("twocities", 98), ("dorrit", 963), ("copperfield", 766), ("expectations", 1400)]
VOCAB, CTX, D, H, L = 2048, 64, 64, 4, 2
KEEP = "abcdefghijklmnopqrstuvwxyz0123456789 .,;:!?'\"-()"
SPLIT = re.compile(r" ?[a-z]+| ?[0-9]+| ?[^ a-z0-9]")


def normalise(s):
    s = s.lower()
    for a, b in (("\u2018", "'"), ("\u2019", "'"), ("\u201c", '"'), ("\u201d", '"'), ("\u2014", " - "), ("\u2013", "-"), ("--", " - "), ("_", "")):
        s = s.replace(a, b)
    s = re.sub(r"\s+", " ", s)
    return re.sub(r" +", " ", "".join(c for c in s if c in KEEP))


def load(corpus):
    train, val, meta = [], [], []
    for name, gid in BOOKS:
        raw = open(os.path.join(corpus, name + ".txt"), encoding="utf-8-sig").read()
        a = raw.index("*** START OF"); a = raw.index("\n", a); b = raw.index("*** END OF")
        t = normalise(raw[a:b]).strip()
        cut = t.rfind(" ", 0, int(len(t) * .95))
        train.append(t[:cut]); val.append(t[cut:])
        meta.append(dict(name=name, gutenberg=gid, chars=len(t), bank=len(re.findall(r"\bbank\b", t)), sha256=hashlib.sha256(raw.encode()).hexdigest()[:16]))
    return train, val, meta


def train_bpe(texts, size):
    """Repeatedly fuse the most frequent neighbouring pair. Ties go to the alphabetically first pair."""
    words = collections.Counter(w for t in texts for w in SPLIT.findall(" " + t))
    seqs = [(list(w), n) for w, n in sorted(words.items())]
    vocab = sorted(set(KEEP)); merges = []
    pairs, where = collections.Counter(), collections.defaultdict(set)
    for i, (s, n) in enumerate(seqs):
        for p in zip(s, s[1:]): pairs[p] += n; where[p].add(i)
    while len(vocab) < size:
        best = min(pairs, key=lambda p: (-pairs[p], p))
        merges.append(best); vocab.append(best[0] + best[1])
        for i in list(where[best]):
            s, n = seqs[i]
            for p in zip(s, s[1:]): pairs[p] -= n; where[p].discard(i)
            o, j = [], 0
            while j < len(s):
                if j + 1 < len(s) and (s[j], s[j + 1]) == best: o.append(s[j] + s[j + 1]); j += 2
                else: o.append(s[j]); j += 1
            seqs[i] = (o, n)
            for p in zip(o, o[1:]): pairs[p] += n; where[p].add(i)
        del pairs[best]
    return vocab, merges


class BPE:
    def __init__(self, vocab, merges):
        self.vocab = vocab; self.id = {t: i for i, t in enumerate(vocab)}
        self.rank = {tuple(m): i for i, m in enumerate(merges)}; self.cache = {}

    def word(self, w):
        if w not in self.cache:
            s = list(w)
            while len(s) > 1:
                r, i = min((self.rank.get(p, 1e9), i) for i, p in enumerate(zip(s, s[1:])))
                if r == 1e9: break
                pair = (s[i], s[i + 1]); o, j = [], 0
                while j < len(s):
                    if j + 1 < len(s) and (s[j], s[j + 1]) == pair: o.append(s[j] + s[j + 1]); j += 2
                    else: o.append(s[j]); j += 1
                s = o
            self.cache[w] = [self.id[x] for x in s]
        return self.cache[w]

    def encode(self, text):
        return [i for w in SPLIT.findall(" " + normalise(text).strip()) for i in self.word(w)]


# ---------------------------------------------------------------- training (torch)
def make_model(d, heads, layers, vocab, ctx):
    import torch, torch.nn as nn, torch.nn.functional as F

    class Block(nn.Module):
        def __init__(s):
            super().__init__()
            s.ln1, s.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
            s.q, s.k, s.v, s.o = (nn.Linear(d, d, bias=False) for _ in range(4))
            s.up, s.down = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

        def forward(s, x):
            B, T, _ = x.shape; h = s.ln1(x)
            f = lambda m: m(h).view(B, T, heads, d // heads).transpose(1, 2)
            a = F.scaled_dot_product_attention(f(s.q), f(s.k), f(s.v), is_causal=True)
            x = x + s.o(a.transpose(1, 2).reshape(B, T, d))
            return x + s.down(F.relu(s.up(s.ln2(x))))

    class Tiny(nn.Module):
        def __init__(s):
            super().__init__()
            s.tok, s.pos = nn.Embedding(vocab, d), nn.Embedding(ctx, d)
            s.blocks = nn.ModuleList(Block() for _ in range(layers)); s.ln = nn.LayerNorm(d)
            for n, p in s.named_parameters():
                if p.dim() == 2: nn.init.normal_(p, std=.02 / (math.sqrt(2 * layers) if n.endswith(("o.weight", "down.weight")) else 1))

        def forward(s, i):
            x = s.tok(i) + s.pos.weight[:i.shape[1]]
            for b in s.blocks: x = b(x)
            return s.ln(x) @ s.tok.weight.T
    return Tiny()


def fit(tr, va, d, heads, layers, steps, seed=SEED, bs=64, lr=3e-3, every=500, log=print):
    import torch, torch.nn.functional as F
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed)
    tr, va = torch.tensor(tr), torch.tensor(va)
    m = make_model(d, heads, layers, VOCAB, CTX); opt = torch.optim.AdamW(m.parameters(), lr=lr, betas=(.9, .99), weight_decay=.01)
    n = min(400, (len(va) - 1) // CTX); vx = va[:n * CTX].view(n, CTX); vy = va[1:n * CTX + 1].view(n, CTX)
    nt = min(400, (len(tr) - 1) // CTX); tx = tr[:nt * CTX].view(nt, CTX); ty = tr[1:nt * CTX + 1].view(nt, CTX)
    ev = lambda x, y: F.cross_entropy(m(x).flatten(0, 1), y.flatten()).item()
    hist = []; t0 = time.time()
    for s in range(steps + 1):
        if s % every == 0:
            with torch.no_grad(): hist.append((s, round(ev(tx, ty), 4), round(ev(vx, vy), 4)))
            log(d, layers, hist[-1], f"{time.time() - t0:.0f}s", flush=True)
        if s == steps: break
        for o in opt.param_groups: o["lr"] = lr * min(1, (s + 1) / 200) * (.05 + .95 * .5 * (1 + math.cos(math.pi * s / steps)))
        ix = torch.randint(len(tr) - CTX - 1, (bs,), generator=g)
        x = torch.stack([tr[i:i + CTX] for i in ix]); y = torch.stack([tr[i + 1:i + CTX + 1] for i in ix])
        loss = F.cross_entropy(m(x).flatten(0, 1), y.flatten()); opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step()
    return m, hist


def tokens(corpus, work):
    p = os.path.join(work, "bpe.json"); tr, va, meta = load(corpus)
    if not os.path.exists(p):
        v, m = train_bpe(tr, VOCAB); json.dump(dict(vocab=v, merges=m, meta=meta), open(p, "w"))
    j = json.load(open(p)); b = BPE(j["vocab"], j["merges"])
    return b, [i for t in tr for i in b.encode(t)], [i for t in va for i in b.encode(t)], meta


if __name__ == "__main__" and sys.argv[1] == "train":
    import torch
    b, tr, va, meta = tokens(sys.argv[2], sys.argv[3])
    print("train tokens", len(tr), "val tokens", len(va), meta, flush=True)
    steps = int(sys.argv[4]) if len(sys.argv) > 4 else 12000
    m, hist = fit(tr, va, D, H, L, steps)
    torch.save(m.state_dict(), os.path.join(sys.argv[3], "model.pt"))
    json.dump(dict(train_tokens=len(tr), val_tokens=len(va), hist=hist, meta=meta, steps=steps), open(os.path.join(sys.argv[3], "train.json"), "w"), indent=1)


# ---------------------------------------------------------------- shipping: int8 rows, float32 scales
def heldout(corpus, bpe):
    """Forty 64-token passages the model never trained on: four from the last 5 percent of each book."""
    out = []
    for t in load(corpus)[1]:
        i = bpe.encode(t); out += [i[k:k + CTX] for k in (0, 640, 1280, 1920)]
    assert all(len(w) == CTX for w in out); return out


def export(work, assets, corpus):
    import torch
    sd = {k: v.numpy().astype(np.float64) for k, v in torch.load(os.path.join(work, "model.pt")).items()}
    j = json.load(open(os.path.join(work, "bpe.json"))); t = json.load(open(os.path.join(work, "train.json"))); W = {}
    b64 = lambda a: base64.b64encode(a.tobytes()).decode()
    for k, a in sd.items():
        if a.ndim == 2:
            s = (np.abs(a).max(1) / 127).astype("<f4")
            W[k] = dict(shape=list(a.shape), q=b64(np.rint(a / s.astype(np.float64)[:, None]).clip(-127, 127).astype("<i1")), s=b64(s))
        else: W[k] = dict(shape=list(a.shape), f=b64(a.astype("<f4")))
    out = dict(cfg=dict(d=D, heads=H, layers=L, ctx=CTX, vocab=VOCAB), keep=KEEP, merges=[list(m) for m in j["merges"]], vocab=j["vocab"], weights=W,
               meta=dict(seed=SEED, steps=t["steps"], train_tokens=t["train_tokens"], val_tokens=t["val_tokens"], params=int(sum(a.size for a in sd.values())),
                         books=[dict(name=m["name"], gutenberg=m["gutenberg"]) for m in t["meta"]]))
    out["heldout"] = heldout(corpus, BPE(j["vocab"], j["merges"]))
    p = os.path.join(assets, "hlw-weights.js")
    open(p, "w").write("/* Written by materials/hlw_reference.py export. Trained on ten public-domain Project Gutenberg texts, seed %d. */\nvar HLW_WEIGHTS = %s;\nif (typeof module !== 'undefined') module.exports = HLW_WEIGHTS;\n" % (SEED, json.dumps(out)))
    print(p, os.path.getsize(p), out["meta"])


class Ref:
    """The forward pass in plain numpy float64, from the shipped file only."""
    def __init__(self, assets):
        s = open(os.path.join(assets, "hlw-weights.js")).read()
        j = json.loads(s[s.index("{"):s.rindex("};") + 1]); self.j = j; self.w = {}
        for k, a in j["weights"].items():
            if "f" in a: self.w[k] = np.frombuffer(base64.b64decode(a["f"]), "<f4").astype(np.float64)
            else: self.w[k] = np.frombuffer(base64.b64decode(a["q"]), "<i1").reshape(a["shape"]).astype(np.float64) * np.frombuffer(base64.b64decode(a["s"]), "<f4").astype(np.float64)[:, None]
        self.bpe = BPE(j["vocab"], j["merges"])

    @staticmethod
    def softmax(z):
        e = np.exp(z - z.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)

    def ln(self, x, n):
        c = x - x.mean(-1, keepdims=True)
        return c / np.sqrt((c ** 2).mean(-1, keepdims=True) + 1e-5) * self.w[n + ".weight"] + self.w[n + ".bias"]

    def forward(self, ids, mask=True, scale=True, positions=True, off=()):
        w, c = self.w, self.j["cfg"]; T = len(ids); d, h = c["d"], c["heads"]; dh = d // h
        x = w["tok.weight"][ids] + (w["pos.weight"][:T] if positions else 0); att, score = [], []
        for l in range(c["layers"]):
            p = f"blocks.{l}."; n = self.ln(x, p + "ln1")
            q, k, v = ((n @ w[p + m + ".weight"].T).reshape(T, h, dh).transpose(1, 0, 2) for m in "qkv")
            s = q @ k.transpose(0, 2, 1) / (math.sqrt(dh) if scale else 1)
            if mask: s = np.where(np.tril(np.ones((T, T), bool)), s, -np.inf)
            a = self.softmax(s); z = a @ v
            for i in range(h):
                if (l, i) in off: z[i] = 0
            x = x + z.transpose(1, 0, 2).reshape(T, d) @ w[p + "o.weight"].T
            m = np.maximum(0, self.ln(x, p + "ln2") @ w[p + "up.weight"].T + w[p + "up.bias"])
            x = x + m @ w[p + "down.weight"].T + w[p + "down.bias"]; att.append(a); score.append(s)
        logits = self.ln(x, "ln") @ w["tok.weight"].T; p = self.softmax(logits)
        loss = [float(-math.log(p[i, ids[i + 1]])) for i in range(T - 1)]
        return dict(att=np.array(att), score=np.array(score), logits=logits, probs=p, loss=loss, mean=float(np.mean(loss)) if loss else None)


if __name__ == "__main__" and sys.argv[1] == "export": export(sys.argv[2], sys.argv[3], sys.argv[4])


# ---------------------------------------------------------------- session b7: our own small scaling and overfitting runs
if __name__ == "__main__" and sys.argv[1] == "runs":
    import torch
    torch.set_num_threads(4)
    b, tr, va, meta = tokens(sys.argv[2], sys.argv[3]); which = sys.argv[4]; res = []
    if which == "size":                      # same data, same 3,000 steps, wider and wider
        for d in (8, 16, 32, 64, 128):
            m, h = fit(tr, va, d, 4, 2, 3000, every=1000); res.append(dict(d=d, params=sum(p.numel() for p in m.parameters()), hist=h))
    else:                                    # same model, same 6,000 steps, less and less text
        for frac in (.01, .1, 1.):
            sub = tr[:int(len(tr) * frac)] if frac == 1 else tr[500000:500000 + int(len(tr) * frac)]
            m, h = fit(sub, va, D, H, L, 6000, every=500); res.append(dict(fraction=frac, tokens=len(sub), hist=h))
    json.dump(res, open(os.path.join(sys.argv[3], f"runs-{which}.json"), "w"), indent=1)


# ---------------------------------------------------------------- canon: what every page number is checked against
CASES = ["he went from the river to the bank", "he went from the money to the bank", "he went from the office to the bank", "we sat on the bank of the river",
         "said mr. micawber, i am", "the claim is open and the policy is new", "the clerk read the policy and the clerk read the", "the river bank and the city bank"]
RUNGS = [("untouched", {}), ("no division by sqrt(d)", dict(scale=False)), ("no positions", dict(positions=False)), ("mask off", dict(mask=False))] + \
        [(f"silence L{l + 1} H{h + 1}", dict(off=[(l, h)])) for l in range(L) for h in range(H)] + [("silence all eight heads", dict(off=[(l, h) for l in range(L) for h in range(H)]))]

if __name__ == "__main__" and sys.argv[1] == "canon":
    r = Ref(sys.argv[2]); V = r.j["vocab"]; full, summ = [], dict(sentences=[], ladder=[])
    for c in CASES:
        ids = r.bpe.encode(c)
        for name, k in RUNGS:
            o = r.forward(ids, **k); full.append(dict(text=c, rung=name, ids=ids, att=o["att"].ravel().tolist(), last=o["logits"][-1].tolist(), loss=o["loss"]))
            if name == "untouched":
                t = np.argsort(-o["probs"][-1], kind="stable")[:5]
                summ["sentences"].append(dict(text=c, tokens=[V[i] for i in ids], mean=o["mean"], next=[[V[i], float(o["probs"][-1][i])] for i in t],
                    last_row={f"L{l + 1}H{h + 1}": [round(float(x), 4) for x in o["att"][l, h, -1]] for l in range(L) for h in range(H)}))
    for name, k in RUNGS: summ["ladder"].append([name, float(np.mean([r.forward(w, **k)["mean"] for w in r.j["heldout"]]))])
    full.append(dict(ladder=summ["ladder"])); json.dump(full, open(sys.argv[3], "w")); json.dump(summ, open(sys.argv[4], "w"), indent=1)
    for n, v in summ["ladder"]: print(f"{n:28s} {v:.4f}  {v - summ['ladder'][0][1]:+.4f}")

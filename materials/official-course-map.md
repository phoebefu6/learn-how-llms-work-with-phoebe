# Official course map - learn-how-llms-work-with-phoebe

"How LLMs Work: From Next-Word Guesser to Transformer". Bucket ai, diff 2, audience both.
Two tracks: Foundations f1-f6 (no code) and Builder b1-b8 (pencil and JavaScript in the page), 45 min each, 14 sessions.
Built 2026-12-30. Re-verify before every delivery: context window sizes, tokenizer behaviour of current products,
anything said about current assistants, and whether the 2023 findings on long inputs still hold for the model in use.

Evidence tiers:
- **READ** = read at the primary source in this build. "abstract" means only the abstract page was read.
- **RUN** = printed by code in this repo.
- **REPORTED** = secondary or remembered; the page says "reported" or hedges.
- **CONSTRUCTED** = invented for teaching, labelled on the page (the Inkwell help desk, clause 14.3, all customer messages).

## 1. The bench model (RUN)

Trained by `hlw_reference.py train`; exported by `export`; canon by `canon`; checked by `node compare-canon.js <full.json>`.
- Text: ten Project Gutenberg books, ids 289, 308, 76, 245, 74, 1661, 98, 963, 766, 1400, lower-cased. 2,412,928 training tokens, 126,582 validation tokens.
- Tokenizer: byte-pair-style merges on characters, 48 characters + 2,000 merges = 2,048 rows.
- Model: 2 layers, 4 heads of 16, width 64, context 64, learned positions, norm before each part, ReLU MLP of 256, tied unembedding. 234,752 numbers.
- Run: 12,000 steps, seed 20261230, CPU. Loss train / validation: step 0 7.647; 1,000 4.300 / 4.427; 6,000 3.958 / 4.131; 12,000 3.8401 / 4.0468.
- Weights shipped as 8-bit rows with a float scale per row. The Python canon reads the shipped weights, so both sides use the same numbers.
- Agreement: 292,279 values compared, largest gap 2.31e-14. The comparison fails on a planted fault (`--plant`).

Ladder, mean loss on 40 held-out passages of 64 tokens: untouched 3.895; no square root 4.255; no positions 4.809; mask off 5.251;
all heads silenced 5.239; single heads L1H1 +0.043, L1H2 +0.207, L1H3 +0.129, L1H4 +0.298, L2H1 +0.067, L2H2 +0.052, L2H3 +0.055, L2H4 +0.054.

"bank" to fifth word, L1 H1, "he went from the X to the bank": river 0.29, office 0.18, money 0.14. Next guess is a comma each time (18.5, 19.0, 19.0 percent).
What the model does NOT show, and the pages say so: no change of answer between river and money; no induction head (best 0.021; repeated random tokens 13.15 then 13.35);
the head that looks at "river" is the cheapest one to lose.

## 2. Sessions

| Page | Covers | Numbers come from |
|---|---|---|
| f1 | the generation loop, temperature, sampling | arithmetic on the page; f1 pencil table |
| f2 | subword tokens, languages and code, spelling | b2 steps 5 and 6 |
| f3 | embeddings, static and in-context, bias of the library | b3 step 5 |
| f4 | attention weights, causal mask, heads | live bench, explore mode; b5 step 2 |
| f5 | block, stack, parameters, base model and assistant | b6 step 4 |
| f6 | hallucination traced, confidence, cutoff, window, position | constructed trace |
| b1 | bigram table, cross-entropy, generation | b1.js |
| b2 | byte pair encoding: train, encode, vocabulary size | b2.js |
| b3 | embedding lookup, dot product, unembedding, softmax | b3.js |
| b4 | Q, K, V, mask, softmax, square root | b4.js |
| b5 | multi-head, positions, induction hunt | b5.js |
| b6 | residual stream, layer norm, MLP, parameter count | b6.js |
| b7 | scaling, overfitting, compute-optimal training | b7.js, from section 3 |
| b8 | the bench | canon-summary.json |

Every build-along lives in `build-alongs/bN.js`; `node build-alongs/run.js` prints the outputs, `run.js check` proves the page carries the same code.

## 3. Small training runs for b7 (RUN)

`hlw_reference.py runs <corpus> <work> size` (same text, 3,000 steps each) and `... data` (width 64, 6,000 steps each). One seed per run, so read directions, not decimals.

| Run | Numbers or tokens | Training loss | Unseen loss |
|---|---|---|---|
| width 8 | 18,592 numbers | 5.165 | 5.209 |
| width 16 | 40,256 numbers | 4.806 | 4.880 |
| width 32 | 92,800 numbers | 4.392 | 4.514 |
| width 64 | 234,752 numbers | 4.037 | 4.185 |
| width 128 | 666,112 numbers | 3.764 | 3.988 |
| 1% of the text | 24,129 tokens | 0.130 | 18.785 |
| 10% of the text | 241,292 tokens | 3.242 | 5.238 |
| 100% of the text | 2,412,928 tokens | 3.921 | 4.101 |

The 10 percent run was best on unseen text at step 1,000 (4.761), then got worse. The 1 percent run never beat an even guess (7.625) on unseen text at any logged step after 0.

## 4. Sources

READ in full or in the sections used:
- Vaswani et al., "Attention Is All You Need", 2017, arXiv 1706.03762 (sections 3.1 to 3.5, footnote on variance).
- Elhage et al., "A Mathematical Framework for Transformer Circuits", 2021 (stream as channel; zero-layer model = bigram statistics).
- Olsson et al., "In-context Learning and Induction Heads", 2022 (needs two layers; evidence strong for small attention-only models, correlational for large ones). First part of the paper only.
- Lindsey et al., "On the Biology of a Large Language Model", 2025 (declining by default, known-entity misfire; selected examples, one model).
- Hoffmann et al., "Training Compute-Optimal Large Language Models", 2022, arXiv 2203.15556.
- OpenAI GPT-2 `model.py`, Hugging Face GPT-2 configuration and model card. Karpathy minbpe notes and "Zero to Hero" lecture list.
- Alammar, "The Illustrated GPT-2" (117M and 124M note). Sanderson, 3Blue1Brown attention lesson, April 2024 (text version).

READ at abstract level only: Kaplan et al. 2020 (2001.08361); Sennrich et al. 2015 (1508.07909); Su et al. 2021 (2104.09864); Liu et al. 2023 (2307.03172);
Petrov et al. 2023 (2305.15425); Ahia et al. 2023 (2305.13707); Ouyang et al. 2022 (2203.02155); Kalai et al. 2025 (2509.04664);
Jain and Wallace 2019 (1902.10186); Wiegreffe and Pinter 2019 (1908.04626).

REPORTED on the pages: "most open models use rotary positions"; order leaking through the mask; facts edited through MLP weights; king and queen; newer tokenizers narrowing the language gap.

Contested, taught as open: whether attention explains an answer (f4, b8); where facts are stored (f5, b6); why models hallucinate (f6, Kalai et al. is one argument).

## 5. Seams with neighbours

deep-learning (backpropagation, networks in general), nlp-text-analytics (classic text processing), rag (vector search, chunking), llm-inference (KV cache, quantisation, serving),
fine-tuning-slm (adapting a model), post-training-reasoning (instruction and preference training; planned, no link until it exists), world-models (predicting states rather than tokens),
prompt-engineering (asking well), ai-observability (cost of tokens), ai-literacy (one-page overview for everyone).

## 6. Not covered, on purpose

Backpropagation, optimisers, mixture of experts, state-space models, multimodal input, serving and quantisation, prompting technique, product comparisons.

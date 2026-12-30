<!-- learn-with-phoebe hub banner -->
> ### 📚 Part of [**Learn with Phoebe**](https://phoebefu6.github.io/learn-with-phoebe/)
> The shelf of 272 free, hands-on courses on AI, data, and the craft around them. **[Browse every course ↗](https://phoebefu6.github.io/learn-with-phoebe/)**
<!-- /learn-with-phoebe hub banner -->

# How LLMs Work

Fourteen 45-minute sessions on what happens inside a large language model, by Phoebe Fu.

- **Foundations track (6 sessions, no code):** one token at a time, text becomes pieces, words as places, looking back, stack and scale, and why it is confidently wrong.
- **Builder track (8 sessions, pencil and JavaScript):** the counting model, tokens from scratch, vectors in and scores out, self-attention by hand, many heads and word order, the block and the residual stream, training at scale, and the look-back bench.

The bench runs a real two-layer transformer in the browser: 234,752 numbers, trained with a fixed seed on ten public-domain novels from Project Gutenberg. A separate Python implementation checks every value it shows. To repeat the training and the check, see `materials/hlw_reference.py` and `materials/compare-canon.js`.

Open `index.html` to start. Static HTML, no build step.

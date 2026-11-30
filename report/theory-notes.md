# Theory notes for the report

Everything below is written to be *adapted* into the technical report (4–6 pages). It is
organised by report section, and the vocabulary matches `report/outline.md`.

Two rules for using it:

1. Do not paste it wholesale — the report is graded on your own concise writing.
2. Every claim about *our* numbers must be re-read against `results/results.md` after the
   full grid finishes; the numbers quoted here are from 3 seeds unless stated otherwise.

---

## §2 Method — the mechanism

### 2.1 What attention computes

A transformer encoder is a stack of blocks whose core is **scaled dot-product attention**:

```
Attention(Q, K, V) = softmax( Q·Kᵀ / √d_k ) · V
```

Shapes for one window (B = batch, T = timesteps, D = d_model, H = heads, d_k = D/H):

| tensor | shape | meaning |
|---|---|---|
| X | B × 128 × 9 | input window |
| token embedding | B × 128 × 64 | each timestep projected to D numbers |
| Q, K, V per head | B × 4 × 128 × 16 | queries, keys, values |
| Q·Kᵀ | B × 4 × 128 × 128 | similarity between every pair of timesteps |
| attention weights | B × 4 × 128 × 128 | rows sum to 1 |
| output | B × 128 × 64 | weighted sums, heads concatenated |

**Intuition to put in the report.** Attention is a *soft, differentiable dictionary
lookup*. Every position emits a **query** ("what am I looking for?"), every position
advertises a **key** ("what do I contain?"), and hands over a **value** ("what do I give
you?"). The dot product measures query–key compatibility; softmax turns the scores into
weights that sum to 1; the output is the weighted average of the values. Unlike a real
lookup, nothing is discarded: all positions contribute in proportion to their relevance, so
the whole operation has a gradient and can be learned.

**Why Q, K, V are separate.** They are three learned linear projections of the same input
(`Q = X·W_Q`, etc.). The model therefore learns three different *views* of each timestep:
one optimised for asking, one for being matched, one for delivering content. This is why it
is called **self**-attention: the sequence attends to itself.

**Why multiply by V.** The weights alone say *how much*, V says *of what*. The product is a
convex combination, so the output is bounded by the values and gradients flow to both the
weights and the values. The non-differentiable version would be `out_i = V[argmax_j score]`
— a hard lookup whose derivative is zero almost everywhere, so nothing could be learned.

### 2.2 Why √d_k

If query and key entries are roughly independent with unit variance, their dot product is a
sum of `d_k` terms, so its variance is `d_k` and its standard deviation `√d_k`. For
`d_k = 512` that is ≈ 22.6, so score differences reach ~50 before any training.

Softmax with scores that large is **saturated**: one weight is ≈ 1 and the rest ≈ 0. Two
things follow:

* numerically, `exp(100)` overflows float32 (max ≈ 3.4e38);
* the Jacobian of softmax contains the factor `p_i(1 − p_j)`, which is ≈ 0 when one weight
  is 1 — so the gradient reaching `W_Q`, `W_K` **vanishes** and the head stops learning.

Dividing by `√d_k` restores unit variance and keeps the softmax in its responsive range.
Our test `test_scaling_prevents_softmax_saturation` measures exactly this: without scaling
the maximum weight is > 0.99, with scaling it stays below 0.9.

**Suggested sentence:** *"The 1/√d_k factor is a variance-normalisation: it keeps the
pre-softmax scores at unit scale so that the attention distribution neither saturates nor
loses its gradient."*

### 2.3 Multi-head attention

One head can only express one similarity criterion. Multi-head runs H attentions in
parallel on the same input, each with its own `W_Q, W_K, W_V` of width `d_k = D/H`,
concatenates the H outputs and mixes them with `W_O`.

Key points for the report:

* the cost is **unchanged** relative to one wide head, because each head is `H` times
  narrower;
* heads are *not* separate models and are *not* trained separately — they are sub-modules
  inside one block, updated by the same backward pass;
* what each head specialises in is **learned and observed afterwards**, not programmed. In
  our causal model the heads stayed close to uniform (see §6.6); in the bidirectional
  model they stayed almost uniform.

### 2.4 Positional encoding

Self-attention is **permutation-equivariant**: shuffling the timesteps shuffles the outputs
identically, so the mechanism cannot tell "before" from "after". Our test
`test_attention_is_permutation_equivariant_without_position` demonstrates it.

We add a position-dependent vector to every token:

```
PE(pos, 2i)   = sin( pos / 10000^(2i/D) )
PE(pos, 2i+1) = cos( pos / 10000^(2i/D) )
```

* Each dimension pair is a sinusoid with a different wavelength, from ≈ 6.3 (fast, low
  dimensions) to ≈ 62 800 (slow, high dimensions): position behaves like the hands of a
  clock, so every timestep gets a unique fingerprint.
* Because `sin(ω(pos+k))` is a linear combination of `sin(ωpos)` and `cos(ωpos)`, a
  *relative* offset is a fixed rotation of the encoding. A linear layer can therefore learn
  "look k steps back" independently of the absolute position.
* Alternatives to mention: learned position embeddings (more parameters, cannot
  extrapolate), relative/rotary encodings (RoPE, used by modern LLMs), and — relevant for
  sensor data — real timestamps (hour-of-day sin/cos), which we did not use because the
  UCI windows are short and contiguous.

### 2.5 The encoder block

```
x = x + MultiHeadSelfAttention(LayerNorm(x))   # mixes information BETWEEN timesteps
x = x + FeedForward(LayerNorm(x))              # transforms each timestep separately
```

* **Residual connection.** The block learns only the *change* it wants to make. Its
  derivative is `1 + f'(x)`: the sum can still be small, but there is always a direct identity
  path that bypasses f', which is what makes deep stacks trainable: this is
  what makes depth trainable (and what our `--depth` ablation tests).
* **LayerNorm** keeps each timestep's vector at a stable scale; **pre-LN** (normalise
  before the sub-layer) keeps the residual path clean.
* **FFN** is an MLP applied identically to every timestep (`D → 2D → D` here; 4D is the
  usual choice). It cannot mix timesteps — that is attention's job alone. Mnemonic:
  *attention decides who to talk to, the FFN decides what to think about it.*
* **Two variants exist for two ingredients, and both are implemented:**
  the lecture shows the FFN with **ReLU**, while BERT/GPT use **GELU** (`--activation`);
  and LayerNorm can go **before** the sub-layer (pre-LN, slides 10/12) or **after** the
  residual addition (post-LN, slide 15). We default to GELU + pre-LN and run the lecture's
  variants as an ablation (E8) rather than assuming which is better.
  Consequence for parameter counts: post-LN ends every block with a LayerNorm, so it needs
  no final LayerNorm and has exactly 2·D = 128 fewer parameters at D = 64.

### 2.6 Masking and why the causal variant enables early classification

A **causal mask** sets every attention weight from position i to position j > i to zero
(`-1e9` before the softmax, so the weight becomes exactly 0). Consequently the vector at
position t is a function of timesteps 0..t **only**.

That turns "classify from a prefix" from an approximation into an identity: reading the
classifier head at position k−1 is *exactly* the same as feeding only the first k samples.
Our test `test_causal_model_prefix_is_exact` asserts this numerically (perturbing samples
k..127 must not change the prediction), and `test_causal_mask_blocks_the_future` checks the
same property at the attention level.

**Consequence for the readout.** With a causal mask you must **not** mean-pool over all
timesteps: earlier positions have seen less context, and averaging mixes in vectors that
were computed from different prefixes. We therefore read the last position (or a specific
position k−1 for a prefix of length k).

### 2.7 Encoder vs decoder vs encoder–decoder

| shape | attention | used for |
|---|---|---|
| encoder-only | bidirectional | classification / regression on a sequence (our bidirectional model) |
| decoder-only | causal | generation, forecasting (our causal model is this, plus a classification head) |
| encoder–decoder | causal + cross-attention | translation, seq2seq |

The original 2017 transformer was an encoder–decoder for translation. We need no
generation, so encoder-style blocks are enough; the causal variant is a decoder-style block
used as a feature extractor.

---

## §4 Implementation — decisions worth one paragraph each

### 4.1 Own attention, reference implementation only for testing

`src/attention.py` implements Q/K/V projection, head splitting, scaling, masking, softmax,
weighted summation, head concatenation and the output projection. `torch.nn.MultiheadAttention`
appears **only** in `tests/test_attention.py`, where our weights are copied into it and the
outputs are compared (`max |difference| < 1e-5`). That converts "I implemented attention"
into a verified fact.

### 4.2 The anytime objective

For the causal model we compute the cross-entropy at several readout positions
(`15, 31, 47, …, 127`) and average:

```
L = (1/K) Σ_k  CE( head(h_{k}), y )
```

Because of the causal mask, `h_k` is a valid summary of timesteps 0..k, so one model is
trained to be correct at several latencies at once. Two effects are visible in the results:

* it acts as a regulariser (the anytime model scores higher at 128 samples than the
  bidirectional one, despite seeing strictly less information);
* it produces the latency–accuracy curve for free instead of requiring one model per speed.

### 4.3 Fair comparison

All models see the same windows, splits, preprocessing and metrics. The three neural models
also share one optimiser budget (AdamW, same epoch cap and patience); logistic regression is
fitted by scikit-learn's solver and the majority baseline has no optimiser at all.
Parameter counts are reported (67 718 / 54 150 / 54 150) because exact matching across
families is impossible; the two baselines are within 25 % of the transformer. The capacity
experiment (E6, 266 502 parameters) exists precisely so that the comparison cannot be
dismissed as "the transformer was too small".

**Cost is a legitimate comparison axis.** We report training seconds next to accuracy:
≈ 20 s for the CNN versus ≈ 375 s for the transformer on the same 16 CPU cores. A model
that is 1.5 accuracy points better *and* 20× cheaper is strictly preferable for this task.

### 4.4 Cost of attention

The similarity tensor is `B × H × T × T`. With B=32, H=4, T=128 that is 2 097 152 floats =
**8.4 MB** (×3–4 while gradients and activations are alive). Doubling the window to 256
quadruples it. This is the concrete form of the `O(T²)` statement and belongs in the
limitations section.

---

## §5 Design — what each experiment is actually testing

| experiment | design | what it isolates |
|---|---|---|
| E1 headline | 4 models × 3 seeds, identical data | architecture at roughly matched capacity |
| E2 data efficiency | 5 / 10 / 25 / 50 / 100 % of training windows, stratified, 3 seeds | does attention need more data than convolution? |
| E3 leakage | validation = random 15 % of *windows* instead of whole subjects | how much does overlapping-window leakage inflate validation? |
| E4 ablations | remove positional encoding; 1 head; depth 1; depth 3 | which component carries the performance? |
| E5 early classification | prefix lengths 16…128 | accuracy per unit of sensor time |
| E6 capacity | d_model 64 → 128 (266 k parameters) | is the gap a capacity artefact? |
| E7 mask vs objective | causal mask without the anytime loss | does the causal model's gain come from the mask or from multi-position training? |
| E8 lecture variants | FFN activation ReLU vs GELU; post-LN vs pre-LN | do the lecture's architectural choices change anything? |

**Ablation logic** (worth one sentence in the report): an ablation removes exactly one
mechanism and re-runs everything else unchanged, so the difference in the metric is
attributable to that mechanism. If removing positional encoding costs nothing, the model was
not using time order; if 1 head equals 4 heads, the extra heads were redundant.

**Why more than one seed.** Our own data answers this: the same configuration scored 0.8625, 0.8835
and 0.8859 on seeds 0–2 — a spread larger than several of the differences we are discussing.
Reporting the best run would have been actively misleading. This is why every table is
mean ± standard deviation.

---

## §6 Results — the interpretation, with the numbers

All values are macro-F1 on the official test split. Stochastic models: mean ± std over 3
seeds. The deterministic references (logistic regression, majority class) are single runs.

### 6.1 Headline (matched capacity)

| model | params | test macro-F1 | train time |
|---|---|---|---|
| 1D CNN | 54 150 | **0.9152 ± 0.0111** | 20 s |
| transformer, causal + anytime | 67 718 | 0.9001 ± 0.0204 | 375 s |
| transformer, no positional encoding | 67 718 | 0.8972 ± 0.0138 | 190 s |
| GRU | 54 150 | 0.8908 ± 0.0139 | 105 s |
| transformer, bidirectional | 67 718 | 0.8773 ± 0.0128 | 271 s |
| logistic regression | 276 | 0.8260 | 3 s |
| majority class | 1 | 0.0514 | — |

What to write: all deep models beat the classical reference, so the pipeline is sound; the
CNN and the best transformer are within one standard deviation; the cost difference (20×)
is far larger than the accuracy difference.

### 6.1b How to read every difference in this document (statistics)

All comparisons are **paired by seed**: variant A and variant B were trained with the same
seed on the same windows, so pairing removes the "this seed happened to be lucky" component
of the variance. For each pair we report:

* mean difference (A − B);
* a 95 % **bootstrap interval** of that mean;
* how many of the three seeds favour A;
* the exact **sign-flip p-value**, with the honest caveat that three seeds cannot produce a
  two-sided p below 0.25 (there are only 2³ = 8 sign patterns). Five pairs would still only
  reach 0.0625, so even a larger run would not licence a significance claim at 0.05; and
  "equivalent" would require a pre-specified margin plus a power analysis, which we do not
  attempt. Report intervals, not verdicts.

Practical rule for the report: **if the interval crosses zero, call it "not distinguishable
with three seeds"** — not "better", not "worse". This is why most of our ablations are
described as within noise, while the CNN-vs-transformer gap at equal data is not.

The numbers live in `results/stats.json`; the table in `results/results.md` prints
`Δ vs CNN [95% CI]` and the seed win count for every row.

### 6.2 Data efficiency (the money plot)

| fraction | windows | CNN | transformer |
|---|---|---|---|
| model | 5 % | 10 % | 25 % | 50 % | 100 % |
|---|---|---|---|---|---|
| 1D CNN | 0.9013 ± 0.0061 | 0.9010 ± 0.0184 | 0.9209 ± 0.0014 | 0.9217 ± 0.0136 | 0.9152 ± 0.0111 |
| transformer causal+anytime | 0.8432 ± 0.0135 | 0.8601 ± 0.0160 | 0.8863 ± 0.0091 | 0.8792 ± 0.0122 | 0.9001 ± 0.0204 |
| GRU | 0.7954 ± 0.0305 | 0.8685 ± 0.0104 | 0.8612 ± 0.0278 | 0.8837 ± 0.0093 | 0.8908 ± 0.0139 |
| transformer bidirectional | 0.8302 ± 0.0201 | 0.8360 ± 0.0136 | 0.8485 ± 0.0199 | 0.8740 ± 0.0242 | 0.8773 ± 0.0128 |
| logistic regression | 0.7924 | 0.7971 | 0.8155 | 0.8228 | 0.8260 |

* CNN: **flat** — saturated at 296 windows.
* Causal transformer: 0.843 → 0.900 (+5.7 points), with a within-noise dip at 50 %; the CNN's
  lead shrinks from 5.8 to 1.5 points. GRU noisy (0.795 → 0.891); bidirectional and logistic
  regression rise more gently. Do not call it monotone, and do not extrapolate a crossing.
* Safe claim: attention is more data-hungry here. Unsafe claim: "the curves would cross at
  N windows" — we have no data beyond 100 % of this dataset, so do not extrapolate.

### 6.3 Early classification (causal model, exact for any prefix)

| timesteps | 16 | 32 | 48 | 64 | 96 | 128 |
|---|---|---|---|---|---|---|
| sensor time | 0.32 s | 0.64 s | 0.96 s | 1.28 s | 1.92 s | 2.56 s |
| accuracy (3 seeds) | 0.846 ± 0.022 | 0.881 ± 0.019 | 0.890 ± 0.019 | 0.894 ± 0.021 | 0.898 ± 0.022 | 0.900 ± 0.020 |

About 85 % from 0.32 s (three-seed mean; the figure plots the same aggregate). This is exact,
not approximate, because of the causal mask, and a k-sample prediction computes only k
timesteps. The axis is sensor-observation time, not measured inference latency — say
"observation budget" unless you benchmark wall-clock time. Do not compare
it to a truncated CNN as if the conditions were the same — say that the CNN is
out-of-distribution when truncated and would need retraining per latency.

### 6.4 Ablations and capacity: what actually matters

All rows compared with the default transformer, paired by seed; interval = 95 % bootstrap CI
(`results/ablations.md`).

| variation | test macro-F1 | Δ vs default [95% CI] | win |
|---|---|---|---|
| causal + anytime loss | 0.9001 ± 0.0204 | +0.0228 [+0.0142, +0.0285] | 3/3 |
| no positional encoding | 0.8972 ± 0.0138 | +0.0199 [−0.0045, +0.0450] | 2/3 |
| cosine-only positional encoding | 0.8864 ± 0.0065 | +0.0091 [−0.0063, +0.0302] | 2/3 |
| d_model 128, 8 heads (266 k params, 4.9× the CNN) | 0.8863 ± 0.0154 | +0.0090 [−0.0143, +0.0366] | 2/3 |
| depth 3 | 0.8847 ± 0.0102 | +0.0074 [+0.0036, +0.0104] | 3/3 |
| causal mask only | 0.8796 ± 0.0176 | +0.0023 [−0.0046, +0.0128] | 1/3 |
| ReLU instead of GELU | 0.8780 ± 0.0152 | +0.0007 [−0.0053, +0.0082] | 1/3 |
| **default** | 0.8773 ± 0.0128 | — | — |
| post-LN instead of pre-LN | 0.8761 ± 0.0095 | −0.0012 [−0.0130, +0.0081] | 2/3 |
| 1 head instead of 4 | 0.8737 ± 0.0169 | −0.0036 [−0.0179, +0.0072] | 1/3 |
| depth 1 | 0.8665 ± 0.0127 | −0.0108 [−0.0241, −0.0026] | 0/3 |

**What the report should say.** Only three intervals exclude zero, and all three are about
capacity/depth or the training objective:

1. **Not capacity.** Nearly five times the CNN's parameters → +0.9 points, interval includes
   zero, ~3× the training
   time. This kills "your transformer was too small".
2. **Heads are redundant.** One head ≈ four heads. Consistent with near-uniform attention
   (§6.6): if the head does not select, extra heads cannot help.
3. **Positional encoding is not necessary here.** Without it 0.897 ± 0.014, with a
   cosine-only table 0.886 ± 0.007, with the sinusoidal default 0.877 ± 0.013 — every
   pairwise interval includes zero, so the three are indistinguishable with three seeds and
   the *choice* of encoding produced no reliable difference. Explain with the mechanism:
   the model is nearly permutation-invariant, and a 2.56 s activity window is
   distribution-dominated rather than order-dominated. Phrase carefully: *no evidence that it
   is needed, weak evidence that it costs* — not "PE is bad".
4. **The lecture's architectural variants are equivalent to ours.** ReLU ≈ GELU and
   post-LN ≈ pre-LN, so our defaults did not flatter the model. Nice detail: post-LN has the
   smallest seed spread (0.0095 vs 0.0128) but a slightly lower mean.
5. **Depth is the only structural knob with a consistent effect.** 1 layer is worse on all
   three seeds (−1.1, interval excluding zero), 3 layers marginally better on all three
   (+0.7) — but with n = 3 this is "consistent across seeds", not statistically significant
   (see §6.1b). Phrase it that way in the report and slides.

#### 6.4b Mask or objective? (the one clean gain the transformer has)

| variant | test macro-F1 | paired Δ vs previous row |
|---|---|---|
| bidirectional + mean pooling | 0.8773 ± 0.0128 | — |
| causal mask only (loss at the last position) | 0.8796 ± 0.0176 | +0.2 ± 0.9 |
| causal mask + anytime loss | 0.9001 ± 0.0204 | +2.0 ± 1.1 (3/3 seeds positive) |

This decomposition is worth a paragraph in the report because it is *our* contribution and it
is the only place where a design choice gave a reliable improvement:

* causality itself does nothing (+0.2, within noise);
* training the classifier at several positions is what helps (+2.0, consistent across seeds).

Mechanism to explain at the defence: the anytime objective is **deep supervision**. Without
it, only the final position receives a gradient through the classifier head, and the model
can get away with making one good summary at the end. With it, the representation at every
prefix must already be class-discriminative, which regularises the encoder and makes the
readout less dependent on a single lucky position.

Caveat: this is measured on the causal model only, with 3 seeds, on one dataset.

### 6.5 The leakage experiment was inconclusive — and that is a finding too

Design: validation = random 15 % of *windows* (overlapping neighbours in train) vs validation
= whole *subjects*.

| split | val macro-F1 | test macro-F1 | gap |
|---|---|---|---|
| subject-wise | 0.9598 | 0.8773 | 0.0825 |
| window-wise | 0.9607 | 0.8893 | 0.071 |

The expected inflation did not appear. Why: the two splits also differ in **difficulty** —
four particular volunteers vs a random sample of windows from all seventeen — and that
difference is the same order of magnitude as the leak we wanted to measure. The confound
cancels the effect.

Write it as a negative methodological result: we cannot quantify the leak with this design;
we keep the subject-wise split because it is the only one that estimates generalisation to
new people. A clean measurement would hold difficulty constant (e.g. same subjects, but
hold out every other window with a one-window gap) — that is future work.

Do **not** write "window-level validation is fine because the numbers were similar". That
would be the wrong inference from a confounded experiment.

### 6.6 What the attention learned (quantified)

`results/attention_stats_causal.json` and `..._bidirectional.json`, computed over the whole
test split (2947 windows, nine subjects) and compared with the exact uniform baseline:

| model | entropy (1.0 = uniform) | self-attention / chance | lag 0 / uniform | mean at lags ≥ 64 |
|---|---|---|---|---|
| causal | 0.77–0.84 | 1.17–1.42 | 1.14–1.34 | 0.43–0.74 |
| bidirectional | 0.80–0.87 | 0.85–1.02 | 0.85–1.02 | 0.85–1.08 |

* **Both** encoders are only mildly selective (15–23 % below maximum entropy), so do not
  write "the causal model learned to attend, the bidirectional one did not" — that contrast
  was an artefact of normalising causal entropy by log T. The causal model does weight the
  current timestep 1.2–1.4× above chance (the bidirectional one is at chance), but that is a
  weak effect.
* The lag profiles do differ: causal heads are 1.1–1.3× uniform at short lags and 0.4–0.7×
  beyond lag 64 (a weak recency bias); bidirectional heads are flat within ~15 %. Call it a
  *weak recency preference*, not a "learned recency profile".
* The honest reading: attention is present but weakly selective, which is consistent with
  the PE ablation (removing order does not hurt) and explains why the transformer behaves
  like a per-timestep MLP with weighted averaging.
* Three methodological traps, all fixed and worth mentioning in the defence: the first
  version averaged only the first 512 windows (subjects 2 and 4 of 9), normalised causal
  entropy by log T instead of log(i+1), and read the diagonal after dropping row 0 (which
  measures lag 1). See `src/visualize.py`.
* Caveat: one checkpoint, one seed; heads are often redundant. Descriptive claim only.

### 6.7 Errors

SITTING ↔ STANDING dominates (113 sitting→standing, 94 standing→sitting); WALKING and
LAYING are near-perfect. Explanation: with a waist-mounted phone those two static postures
differ mainly in small trunk-angle changes.

### 6.8 Validation vs test

Validation F1 ≈ 0.94–0.98 for all models versus test 0.83–0.92. The four validation
volunteers are systematically easier than the nine test volunteers. Consequences: early
stopping is noisier than it looks; a 5-fold subject-wise cross-validation is the obvious
next step; only the official test number should be quoted as "the result".

### 6.9 One-paragraph summary to adapt for §6

> At matched capacity the transformer matches, but does not beat, a small 1D CNN
> (0.900 ± 0.020 vs 0.915 ± 0.011 macro-F1) while costing about twenty times more training
> time. Neither nearly five times the CNN's parameters, nor one head instead of four, nor depth changes
> alter this picture. The data-efficiency experiment shows why: the CNN is already saturated
> with 296 training windows, whereas the transformer generally improves with data and is
> still 1.5 points behind at 100 %. The attention analysis supplies the mechanism — the bidirectional
> model's heads stayed almost uniform, so the model behaved as a per-timestep MLP with
> average pooling, and removing positional encoding did not hurt it. The transformer does have
> one concrete advantage: with a causal mask it yields an exact accuracy–latency curve
> (85 % from 0.32 s) from a single model.

---

## §7 Discussion — three paragraphs that earn the points

**Paragraph 1 — answer the question directly.** At matched capacity and ~5.9 k windows,
attention does not outperform local convolution on this task: the two are statistically
indistinguishable, and the CNN is ~20× cheaper. The capacity control rules out "too small a
model" as the explanation.

**Paragraph 2 — explain why, with evidence.** The transformer's failure to profit from its
flexibility is visible in three independent measurements: (i) attention entropy stays near
uniform in the bidirectional model, so it degenerates to bag-of-timesteps pooling; (ii) one
head performs as well as four, so the extra heads are redundant; (iii) removing positional
encoding does not hurt, so temporal order adds little to a 2.56 s window classification.
Meanwhile the CNN's locality prior is exactly the structure the data has, and it is
saturated with 296 windows. The causal variant's small advantage suggests that constraints
and multi-position training regularise better than extra capacity.

**Paragraph 3 — state the limits of the claim.** One dataset, one sensor placement, one
sampling rate, one validation split, 3 seeds, models of 34 k–266 k parameters, no
augmentation, no pre-training. Nothing here says "transformers are worse than CNNs" in
general; it says that *for this task and this compute budget*, the simpler model wins on
accuracy per unit of compute and per unit of data. The natural continuation is a larger,
augmented dataset (where the upward trend suggests the transformer would improve) and an
architecture that combines convolutional patch embedding with attention over patches.

## Glossary (report appendix or footnote material)

| term | meaning |
|---|---|
| **tensor** | n-dimensional array; shape = sizes along its axes |
| **attention** | soft weighted lookup: queries matched against keys, weights applied to values |
| **head** | one Q/K/V triple inside a layer = one similarity criterion |
| **layer / block** | attention + FFN + residuals + LayerNorm; maps T×D → T×D |
| **depth / width** | number of blocks / size of D |
| **FFN** | feed-forward network, the position-wise MLP inside a block |
| **PE** | positional encoding |
| **LN / BN** | LayerNorm / BatchNorm (normalise per sample / per batch) |
| **residual** | `x + f(x)`: keeps an identity path for the gradient |
| **ReLU / GELU** | `max(0,x)` / smooth ReLU, the usual transformer activation |
| **GRU / LSTM** | gated recurrent cells with update/reset (GRU) or forget/input/output (LSTM) gates |
| **AdamW** | Adam with decoupled weight decay |
| **macro-F1** | F1 averaged over classes with equal weight, so rare classes count |
| **ablation** | remove one mechanism, re-run everything else, measure the difference |
| **leakage** | information from validation/test accidentally used for training or selection |
| **saturation** | a nonlinearity in its flat region, where the gradient is ≈ 0 |
| **differentiable** | has a useful derivative, so gradient descent can pass through it |
| **path length** | number of sequential operations between two positions (1 in attention, T in an RNN) |
| **inductive bias** | assumptions built into an architecture (locality for CNNs, order-blindness for attention) |

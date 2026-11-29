# Technical report — outline and writing plan

Assignment constraints (from the specification):

* PDF, **4–6 pages** of main text, references do not count towards the limit;
* no separate title page needed — put name, login, variant and date in the header of page 1;
* may be written in Czech, Slovak or English;
* installation instructions belong in the README, **not** in the report;
* all borrowed ideas, texts, figures, data and code must be cited;
* a short paragraph on the use of generative AI is required.

Grading of the report is 5 of 30 points: content, technical quality, form, language,
appropriate use of graphs/tables, and source handling.

---

## Page budget

| § | section | length | content |
|---|---|---|---|
| 1 | Problem and goal | 0.5 p | what the task is, why it is not a toy, the exact research question, what "success" means |
| 2 | Method | 1.0 p | attention + transformer encoder, the formulas, causal masking, why each part exists |
| 3 | Data and preprocessing | 0.5 p | dataset, windowing, subject-wise split, scaler fitted on train only |
| 4 | Implementation | 0.75 p | own attention implementation, verification against PyTorch, the two readout modes, the anytime objective |
| 5 | Experimental design | 0.75 p | models compared, fairness rules, seeds, metrics, what each experiment tests |
| 6 | Results | 1.25 p | the tables and figures below, described in words |
| 7 | Discussion and limitations | 0.75 p | interpretation, what does *not* follow from the results, error analysis |
| 8 | Conclusion | 0.25 p | one paragraph |
| — | References | — | not counted |

---

## 1. Problem and goal

State the task (6-class activity recognition from 128×9 inertial windows), then the
question, verbatim:

> Does a small self-attention encoder beat local convolutional features for windowed
> inertial-sensor activity recognition, and under what conditions does attention pay off?

Say explicitly what would count as an answer: a difference larger than the seed spread in
test macro-F1 (3 seeds for the stochastic models), plus the *shape* of the data-efficiency
and latency curves.

## 2. Method

Explain, in this order (each is one short paragraph + the formula):

1. scaled dot-product attention, with the shape of every tensor;
2. why `/√d_k` (variance argument, saturation, vanishing gradient through softmax);
3. multi-head attention (h independent similarity criteria, concatenated, `W_O`);
4. positional encoding (attention is permutation-equivariant; sinusoidal formula);
5. the encoder block: pre-LN, residual connections, FFN, and the division of labour
   (attention moves information between timesteps, FFN transforms within a timestep);
6. masking: bidirectional vs causal, and why causal ⇒ early classification is exact.

Keep it to ~1 page; the defence is where the depth is tested, not the report.

## 3. Data and preprocessing

UCI HAR citation. State the numbers that matter: 7352 / 2947 windows, 30 volunteers,
128 samples at 50 Hz = 2.56 s, 6 classes. Then the two decisions worth defending:

* the official test split is subject-disjoint; validation holds out 4 of the 21 training
  volunteers (7, 15, 21, 26) because overlapping windows would otherwise leak;
* the standardiser is fitted on the training portion only.

Mention the class balance (~17 % per class) so accuracy is a meaningful number.

## 4. Implementation

* `src/attention.py`: the mechanism written by hand, ~40 lines; `nn.MultiheadAttention`
  used only as a test reference;
* the 27 tests and what each proves (a table is a good use of space here);
* the two readouts: mean-pool (bidirectional) vs last position (causal);
* the anytime objective: loss evaluated at positions 15, 31, …, 127 so one model serves
  several latencies.

## 5. Experimental design

Table of models with parameter counts; the fairness rules (same data, splits and metrics
for all models; one AdamW budget shared by the three neural models, the baselines have
none); 3 seeds for every stochastic model (SEEDS=... for more); early stopping on
validation macro-F1; test held out until training ends, then evaluated once (final metrics
and the prefix curve).

Experiments:

| id | question |
|---|---|
| E1 | which model wins, and by how much? |
| E2 | how much data does attention need to match a CNN? |
| E3 | how much does a leaky window-level split inflate validation? |
| E4 | which component matters: positional encoding, heads, depth? |
| E5 | how many timesteps does each model need to be accurate? (computed inside every training run, not a separate job) |

## 6. Results

Everything is produced by `bash run_experiment.sh` and aggregated by `src/evaluate.py`.

### Tables

* **Table 1** (`results/results.md`, full-data rows): the headline comparison, mean ± std
  over 3 seeds for the stochastic models (single runs for the deterministic baselines), with
  parameter counts and training time. Six rows: CNN, transformer causal+anytime, GRU,
  transformer bidirectional, logistic regression, majority class.
* **Table 2**: data efficiency (5 / 10 / 25 / 50 / 100 % of the training windows, two models).
* **Table 3**: ablations — no PE, 1 head, depth 1, depth 3, d_model 128 — each as Δ against
  the baseline transformer.
* **Table 4** (small): early-classification accuracy per prefix length.

### Figures

* `fig_main_comparison` — headline bars with error bars. The error bars are the point.
* `fig_data_efficiency` — the money plot: CNN flat, transformer rising.
* `fig_early_classification` — accuracy vs sensor time.
* `fig_confusion` — SITTING ↔ STANDING is where every model fails.
* `fig_attention_maps` + `fig_attention_lags` — what the heads look at.
* `fig_training_curves` — convergence and why early stopping matters.

### The three findings to state, in this order

1. **No clear accuracy win.** The CNN (0.915 ± 0.011) and the best transformer
   (0.900 ± 0.020) are within one standard deviation, at ~20× the training cost for the
   transformer, and with twice the seed-to-seed variance.
2. **The gap is not capacity.** Nearly five times the CNN's parameters (266 k vs 54 k) buys ~1
   point. One head performs like four; depth changes are within noise.
3. **Attention is only mildly selective.** Entropy 0.77–0.84 (causal) and 0.80–0.87
   (bidirectional) on a scale where uniform = 1.0, measured over the whole test set against
   the exact uniform baseline; the causal heads show only a weak recency bias (1.1–1.3×
   uniform at short lags, 0.4–0.7× beyond lag 64). Removing positional encoding did not hurt.
   Together these say the transformer behaves like bag-of-timesteps pooling on this task.

4. **The one reliable design win is the anytime objective, not attention and not the
   mask.** causal-only 0.880 ± 0.018 vs causal+anytime 0.900 ± 0.020 (+2.0, positive in
   3/3 seeds); the mask alone is +0.2 (nothing). Deep supervision keeps every position's
   representation class-discriminative. This is your own contribution and should be the
   fourth headline finding.

Plus the one positive result for the transformer: the exact early-classification curve,
85 % (three-seed mean) from 0.32 s, from a single causal model.

Describe each figure with its *finding*, not its axes ("the CNN reaches 90 % with 296
windows and stays there; the transformer gains a point per doubling and is still behind at
100 %").

## 7. Discussion and limitations

This is where most reports lose points. Cover at least:

* **Interpretation.** Which differences are larger than the seed-to-seed spread? The CNN
  vs transformer gap is; the ablations (heads, depth, capacity, positional encoding) are
  not. Say so explicitly — it is the strongest sentence in the report.
* **Efficiency.** Attention is O(n²) per layer: quantify it (one `32 × 4 × 128 × 128`
  weight tensor is 8.4 MB in float32, several alive during backpropagation) and note the
  implication for longer windows. Then add the measured cost: ~20× the training time.
* **Data efficiency.** The CNN is saturated at 296 windows while the transformer rises
  ~1 point per doubling. That is the inductive-bias explanation, supported by numbers.
* **The negative results are the interesting part.** (i) removing positional encoding did
  not hurt; (ii) one head equals four; (iii) the wider model gained ~1 point. Together they say
  the bottleneck is data/inductive bias, not model size. Explain the mechanism: attention
  stayed near-uniform, so the model degenerated into bag-of-timesteps pooling.
* **Leakage experiment.** It was inconclusive — the two splits differ in difficulty as well
  as overlap, so the confound cancels the effect. Report the numbers and say honestly that
  the design cannot isolate the leak. Do not conclude "leakage doesn't matter".
* **Limitations.** One dataset, one phone position, one sampling rate, one validation
  split, three seeds per stochastic model, no augmentation, no streaming implementation, no
  cross-validation.
  The PE result is suggestive (n = 3), not established.
* **What does not follow.** The result does not say that transformers are "better" or
  "worse" in general, only on this data and budget. State the continuation: a larger
  augmented dataset (where the monotone trend suggests the transformer would improve) and a
  conv-stem + attention hybrid.

## 8. Conclusion

Three sentences: question, answer, what you would do next.

---

## Defence plan (10 minutes: 3 talk + 7 questions)

Slides (3–5):

1. problem + why it is not text generation;
2. the mechanism in one diagram (Q/K/V, the formula, the mask);
3. the experiment grid;
4. the two money figures (data efficiency, early classification);
5. one honest limitation.

Have `src/explain.py` open in a terminal during the defence: it prints one real window's
path through the network (embedding → Q/K/V → softmax row → masked future → FFN → readout →
probabilities) and is the fastest way to answer "show me what the model actually did" or
"explain this number". `docs/lecture-mapping.md` lets you answer "where is slide 14
implemented".

Prepare to be asked, and be able to answer on paper:

* write `softmax(QKᵀ/√d_k)V` and explain every symbol;
* why divide by `√d_k`; what happens without it;
* why positional encoding is normally necessary — and why it *was not* here (be
  ready for this to be challenged; the honest answer is the data is nearly order-blind at
  window scale, and the measurement is only n = 3);
* what the causal mask guarantees, and the two lines of code that implement it;
* why validation is split by subject; what leakage would do to the numbers;
* why `mean ± std` over seeds instead of the best run;
* read any line of `src/attention.py` and say what it does.

---

## Use of generative AI — template

> Generative AI tools were used for (a) drafting and debugging parts of the Python
> implementation, (b) suggesting the structure of the experiment scripts, and (c) language
> editing of this report. All code was reviewed line by line, the experiments were designed
> and executed by the author, and the interpretation of the results is the author's own.
> No results were generated by an AI system.

Adjust to what is actually true. The assignment allows AI assistance but requires that you
understand everything you submit and can explain it at the defence.

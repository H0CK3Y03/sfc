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

Say explicitly what would count as an answer: a statistically meaningful difference in
test macro-F1 over 5 seeds, plus the *shape* of the data-efficiency and latency curves.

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
* the 8 tests and what each proves (a table is a good use of space here);
* the two readouts: mean-pool (bidirectional) vs last position (causal);
* the anytime objective: loss evaluated at positions 15, 31, …, 127 so one model serves
  several latencies.

## 5. Experimental design

Table of models with parameter counts; the fairness rules (same data, same optimiser
budget, same metrics); 5 seeds for the headline comparison, 3 for secondary; early
stopping on validation macro-F1; test evaluated once.

Experiments:

| id | question |
|---|---|
| E1 | which model wins, and by how much? |
| E2 | how much data does attention need to match a CNN? |
| E3 | how much does a leaky window-level split inflate validation? |
| E4 | which component matters: positional encoding, heads, depth? |
| E5 | how many timesteps does each model need to be accurate? |

## 6. Results

Figures and tables available in `results/` (all reproducible via `bash run_experiment.sh`):

* `results.md` — the main table (mean ± std over seeds) → put in the report as Table 1;
* `fig_main_comparison` — Figure 1, headline comparison with error bars;
* `fig_data_efficiency` — Figure 2, the money plot: macro-F1 vs training fraction;
* `fig_early_classification` — Figure 3, accuracy vs timesteps available;
* `fig_confusion` — Figure 4, where the transformer fails;
* `fig_attention_maps`, `fig_attention_lags` — Figure 5, what the heads learned;
* `fig_training_curves` — appendix/subsection if space permits.

Describe each figure in one sentence that states the *finding*, not the axes
("the CNN matches the transformer with 10 % of the data, but loses 2 points at 100 %").

## 7. Discussion and limitations

This is where most reports lose points. Cover at least:

* **Interpretation.** Which differences are larger than the seed-to-seed spread? Any
  difference smaller than the error bars is not a result, say so.
* **Efficiency.** Attention is O(n²) per layer: quantify it (one `32 × 4 × 128 × 128`
  weight tensor is 8.4 MB in float32, and several are alive during backpropagation) and
  note the implication for longer windows.
* **Data efficiency.** If the CNN wins at low fractions, that is the expected
  inductive-bias trade-off, not a failure of the transformer.
* **Leakage experiment.** Report the val-test gap under both split modes; this is a
  methodological contribution in itself.
* **Limitations.** One dataset, one phone position, one sampling rate, one validation
  split, small models, no streaming implementation, no cross-validation.
* **What does not follow.** The result does not say that transformers are "better" or
  "worse" in general, only on this data and budget.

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

Prepare to be asked, and be able to answer on paper:

* write `softmax(QKᵀ/√d_k)V` and explain every symbol;
* why divide by `√d_k`; what happens without it;
* why positional encoding is necessary;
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

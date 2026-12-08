# How to show them what we made — the 10-minute defence

Format from the assignment and the grading sheet: **~3 min presentation (3–5 slides) + ~7 min
discussion**. They have already read the report and run the project, so do not re-explain
everything — show the *one* thing that is most convincing for each claim, and let the code and
figures answer questions.

---

## 0. Before you enter the room (5 minutes, do this once)

```bash
cd "/path/to/project"
.venv/bin/python tests/test_attention.py        # must print 32/32
ls results/fig_*.png                            # figures exist
ls models/har_causal_transformer.pt             # bundled checkpoint exists
ls data/raw/UCI\ HAR\ Dataset                    # dataset present
```

Have these open in tabs/windows:

| tab | what |
|---|---|
| PDF | `report/report.pdf` (p. 3–4: results tables; p. 4–5: discussion) |
| PDF | `slides/slides.pdf` |
| image | `results/fig_data_efficiency.png` (5 models) |
| image | `results/fig_early_classification.png` (transformer **and** CNN) |
| image | `results/fig_attention_maps.png` (only if asked about attention) |
| terminal | project root, `.venv` activated or not (scripts handle it) |

If the laptop has no network: everything above is local; only `install.sh` needs the network,
and it is already done.

**Warm the demo cache** once (`bash run_explain.sh --class SITTING --timesteps`): it takes ~2 s
after the first run and creates `results/inspect_sitting*`.

---

## 1. The 3-minute talk (5 slides, 10 + 50 + 50 + 30 + 30 s = 2:50)

Do not read the slides. Each slide has one job.

### Slide 1 — the question (10 s)
*"I compared a transformer encoder with a 1D CNN, a GRU and a logistic regression on six
activities from 2.56-second inertial windows. The question was whether self-attention beats
local convolution at this scale."*

### Slide 2 — question, method and evaluation (50 s)
*"The question is whether self-attention beats a 1D CNN on 2.56-second windows. I used UCI HAR,
128×9 windows and six activities, and compared four models. The test split is subject-disjoint,
four held-out volunteers are used for validation, the scaler is fitted on training data only,
and every stochastic model is run with three seeds; differences are paired 95 % intervals. The
contribution is a hand-written multi-head attention block trained with a causal mask and an
anytime loss (the loss is evaluated at every prefix)."*

Point at the formula and say: *"Q, K and V are three learned views of the same window; scores
are Q·Kᵀ scaled by 1/√d_k; softmax makes each row a distribution; multiplying by V routes
information. The causal mask makes position t a function of timesteps 0..t, so a prediction
from k samples is exact."*

Then: *"It is implemented by hand in `src/attention.py` and verified against PyTorch's
implementation — the outputs agree to better than 10⁻⁵, with 32 unit tests."*

### Slide 3 — the main result (50 s) ← show the table and the data-efficiency figure
*"The CNN has the higher point estimate, 91.5 ± 1.1 against 90.0 ± 2.0 for the best
transformer. The paired difference is −1.5 points with a 95 % interval of [−4.1, +0.6]. The
interval crosses zero, so with three seeds the difference is not distinguishable — which is not
the same as equivalence. At matched capacity there is no detectable advantage for attention,
and training takes about nineteen times longer."*

Then point at the data-efficiency plot: *"The CNN is flat from 296 windows; the transformer
gains 5.7 points with data and is still behind at 100 %. The training times are from a 16-core
CPU, not the grader's two-vCPU machine."*

### Slide 4 — prefix prediction (30 s) ← show the figure
*"The one consistent design gain is exactness: one causal model, trained with the anytime loss,
gives an exact accuracy-versus-sensor-time curve. The CNN curve is a truncated CNN evaluated at
each prefix, not a model retrained for every prefix. At 16 samples (0.32 s) it is comparable;
from 32 samples it is better. The gain is exactness and one model, not a clear accuracy gain.
The x-axis is the sensor-observation budget, not measured latency."*

### Slide 5 — conclusion (30 s)
*"So the answer is: the CNN has the higher point estimate — 1.5 points — and trains about
nineteen times faster. With three seeds the interval is too coarse to call that a difference,
and the wider-model comparison is confounded because it also changed the learning rate, epochs
and patience. Validation on four subjects is near-saturated, so early stopping is noisy; more
seeds and subject-wise cross-validation are the next steps. The bottom line: the exact prefix
curves are the contribution; the accuracy gap is not resolvable with three seeds."*

---

## 2. The 7 minutes of discussion — what to show for each question

The grading sheet tells you the categories. Prepare one artifact per category.

### "Show me the attention mechanism" → run it live (5 s)

```bash
bash run_explain.sh --class SITTING
```

Read the output aloud, top to bottom: input → embedding → Q/K/V shapes → a softmax row and the
top-5 attended timesteps → masked future count → FFN → readout → probabilities. Then:

```bash
bash run_explain.sh --class SITTING --head 1
```
for a different head, and point out the line *"weights reproduce the module's own attention:
True"* — the walkthrough is checked against the module.

If they want shapes only: `python src/attention.py`.

### "Show me the prefix / anytime part" → (5 s)

```bash
bash run_explain.sh --class SITTING --timesteps --stride 16
```

*"Each row answers: what would the model say after t samples. It is one forward pass, because
the causal mask makes every prefix a valid readout."* The figure
`results/inspect_sitting_timesteps.png` shows the decision forming over time — including that
it commits to the wrong class here, which is honest.

### "Show me the evaluation" → (10 s)

```bash
bash run_evaluate.sh
```

*"This reads the 96 shipped run logs and rebuilds every table and figure without training."*
Then open `results/results.md`: point at the mean ± std and the "Δ vs CNN [95 % CI]" column.

### "Show me the comparison is fair" → open `report.pdf` §5 and §8.4

Say: same windows, same splits, same metrics, same optimiser budget for the neural models;
parameter counts 67.7 k / 54 k / 54 k; the 4× capacity run was an extra check. **Own the
confound:** *"the wider run also changed the learning rate and epoch budget, so it is not a
pure capacity ablation — that is a limitation I list."*

### "Why does the CNN win?" → `fig_data_efficiency.png` + the entropy numbers

*"Three reasons: local structure is the right prior; the learned attention is nearly uniform
(entropy 0.77–0.87 of the maximum, self weight near chance), so the encoder behaves like a
per-timestep MLP with pooling; and 5.9 k windows is small for attention — the CNN is saturated
at 296 windows."*

### "What does 'indistinguishable' mean?" → report §5

*"Paired per seed, 95 % bootstrap interval, sign counts. The interval for the best transformer
is [−4.1, +0.6]: includes zero. With three seeds the exact sign-flip test cannot go below
p = 0.25, so I say 'cannot detect', not 'equivalent'."*

### "Is the early-classification claim right?" → show Figure 2 **with the CNN curve**

Say the fixed version: *"The accuracy advantage is not there: the truncated CNN is
comparable at 16 and better from 32. The advantage is exactness and one model for every
latency; a fair accuracy comparison would need the CNN retrained per latency."*

### "Show me a training run" → (optional, 2 min, only if there is time)

```bash
.venv/bin/python src/train.py --model transformer --mask causal --anytime-loss \
    --epochs 3 --frac 0.2 --verbose --out /tmp/defence_demo
```
Point at the per-epoch line: train loss down, validation up, `*best` marking the kept
checkpoint.

**Do not** launch `run_experiment.sh` or `run_demo.sh` during the defence unless they ask for a
full pipeline — the first is hours, the second ~2 min on 16 cores but slower on the VM.

---

## 3. If something does not work live

| problem | response |
|---|---|
| no `.venv` / import error | `PY=$(which python3) bash run_explain.sh` if torch is installed; otherwise show the pre-generated `results/inspect_sitting.png` |
| dataset missing | explain uses `data/raw`; if absent, show the saved figures and run `bash install.sh` later — say so plainly |
| terminal too small | `bash run_explain.sh --class SITTING` then scroll, or open `results/inspect_sitting.png`; the figure is the important part |
| they ask for the VM run | *"The automated check ran the install, the demo (1:50), the evaluation and two reproductions in the same VM; here I show the same commands on this machine."* |
| they ask about speed | the reported times are 16-core CPU; the grading VM has 2 vCPU, so the demo took ~2 minutes there |

---

## 4. Ten sentences to have ready (the ones that carry marks)

1. *"Attention is a differentiable lookup: softmax over scaled query–key similarities, applied
   to values."*
2. *"The 1/√d_k factor keeps the softmax out of saturation, where its gradient vanishes — I have
   a test that measures it."*
3. *"The causal mask makes position t depend only on 0..t, so a prefix prediction is exact and
   costs only k timesteps."*
4. *"The anytime loss trains the classifier at several positions at once; it gave the largest
   improvement in the ablation (+2.3 points, 3/3 seeds), but with only three seeds I treat that
   as exploratory."*
5. *"Validation is subject-wise because windows overlap; test is untouched until the end."*
6. *"At matched capacity the CNN has the higher point estimate: −1.5 points, interval
   [−4.1, +0.6]. I cannot detect a difference with three seeds — and that is not equivalence."*
7. *"The CNN is saturated with 296 windows; attention keeps improving, but its point estimate is
   still below the CNN at 100 %."*
8. *"Attention stayed near-uniform, so the encoder behaves like an MLP with pooling; that
   explains both the deficit and why removing positional encoding did not hurt."*
9. *"The capacity run is a wider model under a different optimiser setting, not a pure capacity
   ablation — I say that in the limitations."*
10. *"Everything is reproducible: 96 run logs ship with the archive, and `run_evaluate.sh`
    rebuilds the tables without training."*

---

## 5. What not to say

- Do **not** claim statistical significance. With three seeds, say "consistent across seeds".
- Do **not** claim the models are equivalent, or that capacity does not matter.
- Do **not** claim the early-classification curve is more accurate than the CNN's.
- Do **not** claim the VM was verified beyond what the automated check did (install, demo,
  evaluation, two reproductions, QUICK grid).
- Do **not** improvise numbers: the ones above are the current tables; if asked for a specific
  cell, open `results/results.md` instead of recalling it.

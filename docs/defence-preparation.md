# Defence preparation — every point from the automated grading

Source: `xvesela00-3.pdf` (SFC 2026/2027, "Zpětná vazba k projektu – příprava na obhajobu",
generated 02.12.2026). This file translates the feedback, says what is true, what was fixed
afterwards, and gives you the sentence to say. A separate file, `defence-demo.md`, covers how
to *show* the project.

---

## 1. How the project was checked (know this by heart)

| what they did | result |
|---|---|
| clean Ubuntu 26.10, **Python 3.14, 2 vCPU, 4 GB RAM, no GPU** — same as the SFC VM | environment is fine |
| `install.sh` | completed without intervention, 32/32 tests |
| `run_demo.sh` | finished in **~1 min 50 s** |
| `run_evaluate.sh` over the shipped logs | tables matched the report |
| reproduction: CNN and logistic regression, seed 0 | **exactly** the same numbers as `runs/main` |
| `QUICK=1 bash run_experiment.sh` | ran |
| full grid | **not** run (hours) |

**Takeaway for you:** everything they ran is reproducible, and they verified it. The remaining
criticism is about *wording and scope*, not about the pipeline.

---

## 2. The two concrete bugs they found — both fixed after the check

### 2.1 `install.sh` built the wrong apt package name

`PYVER` is already `"3.14"`, so `python3${PYVER}-venv` produced `python33.14-venv`. apt
rejected it and the fallback (`python3-venv`) succeeded, so it never blocked the install.

**Fixed:** the string is now `python${PYVER}-venv` → `python3.14-venv` (three places: install
message, the apt command, the two hint lines).

**If asked:** "The automated check found that the versioned venv package name was
concatenated wrong; the fallback always worked, and I fixed the name afterwards — the install
still requires no manual step."

### 2.2 Stale comment in `make_submission.sh`

The header said `runs/` is not in the archive, but `runs/main/*.json` **is** (deliberately, so
`run_evaluate.sh` can re-evaluate without training).

**Fixed:** the comment now says what actually ships (JSON logs of `runs/main`, no checkpoints,
no scratch directories).

---

## 3. Strong points — lean on these, they are the bulk of the mark

From the feedback, verbatim in meaning:

1. clear research question and a meaningful non-language application of attention;
2. own implementation of scaled dot-product and multi-head attention, numerically verified
   against PyTorch; causal mask with **exact** prefix prediction and the **anytime objective**
   as an own extension;
3. correct data handling: subject-wise validation, standardisation from the training
   (sub)set, test never used for model selection;
4. rich evaluation: several baselines including a trivial one, 3 seeds, paired comparison,
   architecture ablations, data-efficiency study; the inconclusive leakage experiment is
   reported honestly; limitations are stated;
5. excellent reproducibility: logs of all runs, a stored model with instructions, a shortened
   variant, a script for the step-by-step network pass.

You do not need to *prove* these again; you need to be ready to **show** them (see
`defence-demo.md`).

---

## 4. The five weaknesses — and what to say to each

### 4.1 "The early-classification curve is presented as the one clear advantage, but Figure 2 also shows a truncated CNN that is comparable at 16 samples and better from 32."

**True, and this was the sharpest point.** The numbers on the same prefixes:

| timesteps | 16 | 32 | 128 |
|---|---|---|---|
| causal transformer (trained on prefixes) | **0.846** | 0.881 | 0.900 |
| CNN (trained on full windows, truncated) | 0.841 | **0.895** | **0.914** |

**Fixed in the report and slides** after the check: the abstract, §6, the figure caption and
the slide now say the transformer's advantage is **exactness and one model for every latency —
not accuracy**, and the CNN curve is acknowledged explicitly.

**Say this:** *"The accuracy advantage is not there: a truncated CNN is comparable
at 16 samples and better from 32. What the causal model gives is that every point is an
exact prefix result from a single trained model, and predicting from k samples computes only k
timesteps. A fair accuracy comparison at a fixed latency would require retraining the CNN for
that latency; we did not do that, so I do not claim the transformer is better."*

### 4.2 "Statistical conclusions rest on 3 seeds; a bootstrap interval from three differences is very coarse, so claims like 'only depth and the anytime objective matter' are stronger than the data."

**True.** With n = 3 the exact sign-flip test cannot go below p = 0.25 (two-sided), and with
five seeds only 0.0625. Every "difference" you report is *consistent across seeds*, not
significant.

**Prepared wording:** *"I report a paired 95 % bootstrap interval and the number of seeds in
which A beat B. I do not claim significance: with three seeds the exact test cannot reach
p < 0.05. 'Only depth and the anytime objective matter' should be read as 'those are the only
effects that were consistent across all three seeds'; everything else had intervals that
included zero."*

If pushed: propose the fix — 5–10 seeds, or a pre-registered equivalence margin; both are
future work, not something to hand-wave.

### 4.3 "The capacity experiment changes learning rate, epochs and patience at the same time, so it is not a clean capacity ablation."

**True, and it is the honest weak spot of the ablation set.** The wider model used
`d_model=128, heads=8, lr=5e-4, epochs=60, patience=15` versus the default `64/4, lr=1e-3,
30, 8`.

**Say this:** *"That run is a 'wider model under a different optimiser setting', not a pure
capacity ablation. It shows that no configuration I tried beat the CNN, not that capacity
alone is irrelevant. A clean version would hold lr, epochs and patience fixed and change only
the width — I would run that first with more time."*

Do **not** claim "capacity is irrelevant" as a measured result.

### 4.4 "Validation is almost saturated (val F1 0.95–0.99), so early stopping is very noisy; some runs were selected after 1–3 epochs. Subject-wise cross-validation would help."

**True.** Validation F1 ranges: CNN 0.975–0.990, causal transformer 0.963–0.990, bidirectional
0.932–0.983. Four held-out volunteers are simply easier than the nine test volunteers (the
validation–test gap is 6.8–8.3 points for the neural models), and the validation set has only
1436 windows.

**Say this:** *"Early stopping on four subjects is noisy — the validation score is saturated
and some runs keep an early epoch. That affects model selection, not the test numbers, which
are computed once. The right fix is subject-wise k-fold cross-validation, which I list as the
main future improvement."*

### 4.5 "The report discusses attention maps but contains no attention-map figure; training times are given only for a 16-core machine."

**True.** The maps exist in `results/fig_attention_maps.png` and
`results/fig_attention_lags.png`, and the quantitative summary is in
`results/attention_stats_*.json`, but the 6-page limit kept them out of the PDF. Training
times in the report come from a 16-core CPU; the grading VM has **2 vCPU**, so the demo takes
~2 min instead of ~30 s.

**Say this:** *"The attention maps are in the repository rather than the report, because the
report is limited to six pages; I can show them now."* Then open
`results/fig_attention_maps.png`. For timing: *"the reported times are 16-core CPU; on the
grading VM's two cores everything is roughly an order of magnitude slower, which is why the
demo is the intended short run."*

---

## 5. The checklist the graders say you must be ready for

| they will ask about | where it lives | what to be able to do |
|---|---|---|
| attention in detail: `1/√d_k`, masking, softmax, head splitting, tensor shapes | `src/attention.py` | derive the formula, explain each line, state the shapes |
| readout and prefix path | `src/models.py` (`forward`, `forward_positions`, `forward_prefix`) | why causal reads the last position; why `forward_prefix` truncates |
| anytime loss | `src/train.py` (`train_torch`) | write the loss, explain the target expansion and why it is deep supervision |
| why the CNN wins | report §7, `results/results.md` | inductive bias + near-uniform attention + data hunger |
| what "indistinguishable" means | report §5/§7 | paired difference, bootstrap interval, why not "equivalent" |
| how the interval and sign-flip test are computed | `src/utils.py` (`paired_stats`) | bootstrap over paired differences; enumerate 2ⁿ sign patterns |
| what follows / does not follow from Figure 2, including the CNN curve | report §6 | the exactness argument, not accuracy |
| subject-wise split, failed leakage experiment, noisy validation | `src/data.py`, README §8.5 | reasons and consequences |
| fairness and the capacity ablation | report §5, §8.4 | what is matched, what is confounded |
| explain any part of the code in your own words | everything | practise with `run_explain.sh` and the two-minute tour in `defence-demo.md` |
| how and where you used AI | report *Use of generative AI* | be specific and honest |
| demo + main table/plots | `run_demo.sh`, `run_explain.sh`, `results/` | have them open and working |

---

## 6. Bonus: what else they could ask (with answers)

### 6.1 Mechanics of attention

**Why softmax and not just a normalised dot product?**
Softmax is a smooth argmax: it makes a probability distribution, amplifies differences
(e^x), and is differentiable, so the model can learn *which* positions to attend to.

**Why divide by √d_k?**
If q and k entries have unit variance, their dot product over d_k dimensions has variance
d_k. Without scaling, scores for d_k = 512 have standard deviation ≈ 23, softmax saturates
(one weight ≈ 1), and its Jacobian p(1−p) ≈ 0, so no gradient reaches the projections.
Dividing restores unit variance. We have a test that measures it: max weight > 0.99 unscaled,
< 0.9 scaled.

**What exactly does the mask do?**
Before the softmax we write `torch.finfo(dtype).min` where the mask is False; exp of that
underflows to exactly 0, so forbidden positions get zero weight. `-1e9` would overflow
float16, which is why we use the dtype minimum. A row with no allowed key is rejected.
The mask is lower-triangular for causal models.

**Why is the output a convex combination?**
Each softmax row sums to 1 and is non-negative, so the output is a weighted average of value
vectors and lies between their min and max. That is why attention cannot "invent" values, only
route them.

**Why multi-head instead of one wide head?**
One head yields one weight distribution; h heads keep h different similarity criteria separate
until `W_O` mixes them. Cost is the same: each head is D/h wide.

**What are the tensor shapes in our code?**
`x (B,T,9) → Linear → (B,T,64) → Q/K/V (B,4,T,16) → scores (B,4,T,T) → softmax → weights
(B,4,T,T) → ·V (B,4,T,16) → concat (B,T,64) → W_O (B,T,64)`. `python src/attention.py` prints
this table.

**Why positional encoding, and why sinusoids?**
Self-attention is permutation-equivariant — shuffle the timesteps and the outputs shuffle
identically. Sinusoids give every position a unique fingerprint and make a relative offset a
linear (rotation) map. Alternatives: learned table (more parameters, no extrapolation), RoPE
(relative), real timestamps (relevant for sensors).

**Why did removing positional encoding not hurt?**
Because the learned attention is close to uniform and the readout is mean pooling, the model
is nearly permutation-invariant; a 2.56 s activity window is dominated by the *distribution*
of values rather than their order. We report it with the caveat that the effect is n = 3.

**Residual connection — why?**
`x + f(x)` gives a direct identity path: d/dx = 1 + f′(x), so gradient always has a route that
does not pass through f′. It is what makes depth trainable. (It does not guarantee a non-zero
total gradient — the sum can still be small.)

**Pre-LN vs post-LN, GELU vs ReLU?**
Both implemented (`--norm`, `--activation`). Pre-LN keeps the residual path clean and trains
without warm-up; post-LN is the original paper. We measured both: differences within seed
noise. The lecture shows ReLU and pre-LN on slides 10/12 with a note about post-LN on 15; our
defaults are GELU + pre-LN with ablations.

### 6.2 Our code in particular

**Walk me through `forward_prefix`.**
It validates `1 ≤ k ≤ T`, then `return self.forward(x[:, :k])`. For a causal model, reading the
last position of the truncated window equals reading position k−1 of the full window because
of the mask; a forward hook test asserts the model receives only k timesteps.

**What is the anytime loss?**
Cross-entropy averaged over several readout positions K = {15, 31, …, 127}:
`L = (1/|K|) Σ_k CE(head(h_k), y)`. Each h_k summarises timesteps 0..k under the causal mask,
so one model is trained to be correct at several latencies. It acts as deep supervision; it
gave the largest improvement in the ablation (+2.3 points, 3/3 seeds), though with only three
seeds that is exploratory.

**Why does the causal model beat the bidirectional one?**
The mask restricts information, but the multi-position objective regularises: every prefix
must be class-discriminative. We separated the two effects: the causal mask alone (loss only
at the last position) is worth +0.2 points, while adding the anytime loss is worth +2.3 and
was ahead on all three seeds — so the evidence points to the objective rather than the mask.

**Where is the mask built and applied?**
`build_mask` in `src/attention.py`; applied inside `scaled_dot_product_attention` before the
softmax. The same mask is used in the walkthrough (`src/explain.py`).

**What does the checkpoint contain?**
`state_dict`, the full `config`, and the mean/std used for standardisation (as plain lists, so
`torch.load(weights_only=True)` works). The model is rebuilt from the config.

**Why is `runs/main/*.json` in the archive but not the checkpoints?**
The logs are 0.5 MB and make `run_evaluate.sh` reproducible without training; the checkpoints
are 20 MB and regenerable.

### 6.3 Data and protocol

**Why subject-wise validation?**
Windows overlap by 50 % in time; windows from the same volunteer are nearly the same data. A
random window split would leak. Four volunteers are held out evenly across the sorted ids.

**Why is the scaler fitted only on the training (sub)set?**
Preprocessing is part of the model. For a 5 % run the statistics must come from those 296
windows, otherwise the subset is normalised with data it never sees. Regression-tested.

**What was the leakage experiment and why did it fail?**
We compared validation macro-F1 under a window split (random 15 % of overlapping windows) and
a subject split. Expected: window split inflates validation. Observed: 0.961 vs 0.960, gap
0.071 vs 0.083 — no inflation, because the two splits also differ in *difficulty* and the
confound cancels the leak. We report it as inconclusive rather than a positive result.

**How would you fix the leakage measurement?**
Keep the same subjects in both splits and hold out every other window with a one-window gap,
so only overlap changes. Or measure validation on windows adjacent to training windows vs
distant ones from the same subjects.

**Class balance?**
About 17 % per class; accuracy is meaningful, and macro-F1 is used for selection.

**Why 3 seeds?**
Assignment asks for repeated runs; 3 is enough to see that most differences are of the same
size as seed noise. Cost: the full grid is 6–9 h on 16 cores.

### 6.4 Statistics

**What exactly is the paired difference?**
For each seed we subtract the CNN's test F1 from the transformer's on the *same* seed and data
fraction; we report the mean of those differences, a 95 % bootstrap interval over the three
differences, and how many seeds favour each.

**Why paired?**
Pairing removes the "this seed was lucky" component; independent means would nearly double the
noise.

**Why not a t-test?**
With n = 3 the normal approximation is meaningless. The exact sign-flip test enumerates all
2³ sign patterns; its two-sided minimum is 0.25 (0.0625 at n = 5).

**So what can you claim?**
For the best transformer vs CNN: −1.5 points, [−4.1, +0.6], 1/3 seeds — cannot detect a
difference, which is **not** equivalence. For the bidirectional transformer: −3.8, [−5.6,
−2.0], 0/3 — worse on all three seeds.

**Multiple comparisons?**
We did not correct for them; with ~10 ablations at n = 3, treat every "effect" as suggestive.
The strongest signal is the anytime objective (+2.3, tight interval, 3/3 seeds), but with only
three seeds treat it as exploratory.

### 6.5 Results and interpretation

**Why does the CNN win?**
(i) inductive bias: locality and weight sharing are exactly the structure of sensor windows;
(ii) the transformer's attention stays near-uniform (entropy 0.77–0.87 of the maximum, self
weight 0.85–1.42× chance), so it behaves like a per-timestep MLP with pooling;
(iii) data: 5916 windows is small for attention — the CNN is saturated at 296 windows while
the transformer gains 5.7 points with data and is still 1.5 behind.

**Why is the CNN flat across data fractions?**
Its prior is enough; extra data adds little. The transformer improves but does not catch up
inside the data we have — I do not extrapolate where the curves would cross.

**Where do the models fail?**
SITTING ↔ STANDING (static postures, small trunk-angle difference): 113/94 errors for the
CNN, 106/106 for the causal transformer, out of 2947. The transformer additionally confuses
WALKING_UPSTAIRS with WALKING (~50 per run), i.e. it loses some local temporal structure.

**What is the GRU doing?**
Single-layer, 128 hidden units; strong at short prefixes (0.795 at 5 %, 0.869 at 10 %) but
noisier overall; 0.891 at full data. Sequential and path length T, which is why attention
replaced it — but here it is competitive.

**What does the logistic regression use?**
45 hand-made features (mean, std, min, max, RMS per channel); 0.826. It shows the deep models
add ~6 points over a classical baseline.

**Would a bigger transformer win?**
We tried 266 k parameters (4×): 0.886, interval includes zero vs the 68 k model, ~3× slower.
Larger pre-trained models are out of scope.

**What would you do with more time?**
Subject-wise k-fold CV; a clean capacity ablation; data augmentation (jitter/time-warp);
conv-stem + attention patches; 5–10 seeds; a second dataset (different sensor placement);
maybe a small masked-pretraining experiment.

### 6.6 Engineering

**How is reproducibility enforced?**
One seed sets Python/NumPy/PyTorch; every run writes its full config + seed + history + test
metrics to JSON; reuse of a stored result requires an identical *effective* config and the
same dataset fingerprint; aggregation refuses to mix different configs/fingerprints.

**Why does the code reproduce exactly?**
The grader reproduced CNN and logreg seed 0 exactly. Transformer training can differ in the
fourth decimal of per-epoch losses (threaded reductions) while the final predictions match; we
verified identical predictions and confusion matrices for seed 0.

**What if the window were 256 samples?**
Attention tensors grow 4×; the score matrix for one layer at batch 32, 4 heads is 8.4 MB at
T = 128 and ~34 MB at 256, plus gradients. That is the O(T²) limit and why windows stay short.

**Nothing is installed system-wide except, on images without pip, `python3-pip` and the venv
package.** Everything else lives in `.venv`; the dataset in `data/raw`; logs in `runs/`.

**AI use.**
Say plainly: used for drafting/debugging code, structuring scripts and language editing; all
code was reviewed, all experiments run by you, every number reproducible; the report says
this in its AI section.

### 6.7 Anything else they like to probe

- **What is your own contribution?** Hand-written attention + verification; the anytime
  objective and exact prefix study; the ablation/capacity/PE analysis; the paired statistical
  treatment; the honest negative results.
- **What was hardest?** Getting the causal prefix path exactly right (and proving it) and
  keeping the comparison fair once validation turned out to be noisy.
- **What surprised you?** That removing positional encoding did not hurt, and that attention
  stayed near-uniform; both point the same way.
- **What is *not* a result here?** That transformers are worse than CNNs in general; that the
  models are equivalent; that capacity does not matter (confounded).
- **Did you follow the assignment's "krokování"?** `src/explain.py` prints one window layer by
  layer and `--timesteps` classifies from every prefix; `--verbose` shows convergence per
  epoch; `results/fig_training_curves.png` shows it across models.

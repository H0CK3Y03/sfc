# Attention vs convolution for human activity recognition

A semester project for **SFC (Soft Computing)** implementing a transformer encoder from
scratch and using it for a task that is *not* language modelling: recognising physical
activities from smartphone inertial sensors.

**Research question**

> Does a small self-attention encoder beat local convolutional features for windowed
> inertial-sensor activity recognition — and under what conditions (how much data, how
> many timesteps) does the attention mechanism actually pay off?

A second, smaller question follows from the first: with a **causal** attention mask, one
model can classify from any prefix of the sensor window, which turns the same network into
an *early classifier* ("decide after 0.64 s instead of 2.56 s").

---

## 1. What the program does

Given a window of **128 samples × 9 sensor channels** (2.56 s at 50 Hz from a waist-mounted
phone: 3-axis body acceleration, 3-axis gyroscope, 3-axis total acceleration), the program
predicts one of six activities:

`WALKING`, `WALKING_UPSTAIRS`, `WALKING_DOWNSTAIRS`, `SITTING`, `STANDING`, `LAYING`

Four models are trained on identical data and compared:

| model | type | why it is in the comparison |
|---|---|---|
| **Transformer encoder** | attention over timesteps | the mechanism under study (hand-written, see `src/attention.py`) |
| **1D CNN** | local convolutional features | the strongest simple baseline for sensor data |
| **GRU** | recurrent sequence model | the sequential baseline that attention replaced |
| **Logistic regression** | classical, on 45 hand-made features | the "no deep learning" reference |
| *majority class* | trivial | sanity floor — if nothing beats it, the pipeline is broken |

## 2. Installation

Tested on Ubuntu (SFC VM) with Python 3.10+, no administrator rights needed.

```bash
bash install.sh          # creates .venv, installs CPU PyTorch, downloads data, runs tests
# or, on a machine with an NVIDIA GPU:
bash install.sh --cuda
```

`install.sh` performs, in order:

1. checks `python3 >= 3.9`,
2. creates a local virtual environment in `./.venv` (nothing system-wide),
3. installs PyTorch from the CPU or CUDA wheel index,
4. installs `numpy`, `matplotlib`, `scikit-learn` from `requirements.txt`,
5. downloads the dataset with `data/download.py` (≈ 61 MB, UCI ML Repository),
6. runs the correctness tests of the attention implementation.

Manual equivalent:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python data/download.py
python tests/test_attention.py
```

## 3. Quick start

```bash
bash run_demo.sh
```

Runs the 8 correctness tests, trains a small causal transformer for 3 epochs on 20 % of the
data (≈ 1–2 min on CPU), and writes example attention figures to `results/demo/`.

Single run, with all options visible:

```bash
.venv/bin/python src/train.py --model transformer --mask causal --anytime-loss --epochs 30
```

Full experiment grid (resumable — already-finished runs are skipped):

```bash
bash run_experiment.sh                 # ~5–8 h on CPU
QUICK=1 bash run_experiment.sh         # tiny smoke version of the whole grid
DEVICE=cuda bash run_experiment.sh     # if a GPU is available
.venv/bin/python src/evaluate.py       # tables + figures in results/
```

## 4. Program parameters

`src/train.py --help` lists everything. The ones that matter:

| parameter | default | meaning |
|---|---|---|
| `--model` | `transformer` | `transformer`, `cnn`, `gru`, `logreg`, `majority` |
| `--seed` | `0` | seed for Python, NumPy and PyTorch; written into the result file |
| `--epochs` | `40` | maximum epochs (early stopping usually ends sooner) |
| `--patience` | `8` | stop after this many epochs without validation improvement |
| `--batch-size` | `64` | windows per gradient step |
| `--lr` | `1e-3` | AdamW learning rate |
| `--weight-decay` | `1e-2` | decoupled weight decay (regularisation) |
| `--dropout` | `0.1` | dropout in attention, FFN and before the head |
| `--d-model` | `64` | width of one token (timestep) vector |
| `--n-heads` | `4` | number of attention heads; `d_model` must be divisible by it |
| `--depth` | `2` | number of encoder blocks |
| `--d-ff` | `2·d_model` | hidden width of the position-wise FFN |
| `--mask` | `none` | `none` = bidirectional encoder; `causal` = each timestep sees only the past |
| `--pos-encoding` | `sin` | positional encoding: `sin`, `learned`, `none` (ablation) |
| `--anytime-loss` | off | causal only: also compute the loss at intermediate readout positions |
| `--frac` | `1.0` | fraction of training windows used (data-efficiency experiment) |
| `--val-mode` | `subject` | `subject` = hold out whole volunteers; `window` = random windows (leaky, for the leakage experiment) |
| `--n-val-subjects` | `4` | how many volunteers form the validation set |
| `--out` | `runs` | where JSON results and checkpoints are written |
| `--device` | `auto` | `auto`, `cpu` or `cuda` |

## 5. Project structure

```
.
├── install.sh                 installation (no root, local venv)
├── run_demo.sh                short demonstration run (~2 min)
├── run_experiment.sh          full experiment grid (resumable)
├── requirements.txt
├── data/
│   └── download.py            dataset download, unpacking, checksum, verification
├── src/
│   ├── attention.py           ← hand-written multi-head attention, positional encoding,
│   │                            encoder block. The core of the project.
│   ├── data.py                loading, subject-wise splits, standardisation, subsampling
│   ├── models.py              transformer / CNN / GRU / logreg / majority
│   ├── train.py               one run: train, early-stop, evaluate, log JSON + checkpoint
│   ├── evaluate.py            aggregate seeds → tables (CSV/Markdown) and figures
│   ├── visualize.py           attention heatmaps and attention-by-lag profiles
│   └── utils.py               seeding, metrics, JSON logging
├── tests/
│   └── test_attention.py      8 correctness tests of the attention implementation
├── report/                    technical report (PDF) and its outline
├── runs/                      per-run JSON logs + checkpoints (generated)
└── results/                   aggregated tables and figures (generated)
```

## 6. How the attention is implemented

`src/attention.py` contains the whole mechanism, about 40 lines of real code:

```
Attention(Q, K, V) = softmax( Q·Kᵀ / √d_k ) · V
```

* `Q = X·W_Q`, `K = X·W_K`, `V = X·W_V` — learned linear projections of the same input;
* `Q·Kᵀ` — similarity between every pair of timesteps (an `N × N` matrix);
* `/√d_k` — keeps the softmax out of saturation (see test 4: without it the weights become
  one-hot and the gradient through softmax vanishes);
* `softmax` — row-wise, so each output is a weighted average of the value vectors;
* multi-head — `h` such attentions in parallel, concatenated and mixed by `W_O`;
* positional encoding — sinusoidal, added to each timestep, because attention alone cannot
  tell the order of timesteps (see test 7).

`torch.nn.MultiheadAttention` is used **only** as a reference in the tests, to prove that
the hand-written version produces the same numbers.

### Correctness tests

```bash
.venv/bin/python tests/test_attention.py
```

| test | what it proves |
|---|---|
| `matches_torch_reference` | our attention == PyTorch's implementation (weights copied over) |
| `causal_mask_blocks_the_future` | changing later timesteps does not change earlier outputs |
| `attention_weights_are_normalised` | rows sum to 1; masked entries are exactly 0 |
| `scaling_prevents_softmax_saturation` | without `/√d_k` the softmax is one-hot (>0.99) |
| `positional_encoding` | positions are unique and bounded; learned variant trains |
| `gradients_flow` | every Q/K/V/FFN parameter receives a non-zero gradient |
| `attention_is_permutation_equivariant_without_position` | the mechanism is order-blind without PE |
| `causal_model_prefix_is_exact` | a prediction after k samples uses exactly k samples |

## 7. Experimental protocol

Rules that the whole pipeline follows (and that the report defends):

* **Splits.** The official UCI train/test split is used unchanged; the test set is
  evaluated once per run, at the end. The official train part is split by **subject**:
  4 of its 21 volunteers become the validation set (~19 % of the windows). Windows overlap
  in time, so a window-level validation split would leak information between train and
  validation — `--val-mode window` exists to *measure* that leak (experiment E3).
* **Preprocessing.** Per-channel mean/std computed from the training windows only, after
  the split, and applied unchanged to validation and test.
* **Model selection.** Early stopping on validation macro-F1; test is never used for any
  decision.
* **Stochasticity.** 3 seeds for every number reported here (the script defaults to 5 for
  the headline comparison; 3 already shows that several of the differences we discuss are
  the same size as the seed noise), `mean ± std` always; a single run is never presented as
  "the result".
* **Fairness.** Same windows, same optimiser budget, same metrics for all models.
  Parameter counts are reported because exact matching across families is impossible;
  all models have nearly the same size (transformer 68 k, CNN 54 k, GRU 54 k).
* **Metrics.** Accuracy and macro-F1 (equal weight per class), plus per-class recall and a
  confusion matrix.
* **Reproducibility.** Each run writes `runs/<variant>__seed<k>.json` with the full
  configuration, per-epoch history, test metrics and the early-classification curve.
  Checkpoints go to `runs/ckpt/`.

## 8. Results

All numbers below are on the **official UCI test split** (2947 windows from 9 volunteers
never seen in training), mean ± standard deviation over **3 seeds**. The test set was
evaluated once per run; nothing in the model-selection loop ever saw it.

### 8.1 Headline comparison (approximately matched capacity)

| model | params | test accuracy | test macro-F1 | train time |
|---|---|---|---|---|
| **1D CNN** | 54 150 | **0.9140 ± 0.0108** | **0.9152 ± 0.0111** | **20 s** |
| transformer, causal + anytime loss | 67 718 | 0.9004 ± 0.0203 | 0.9001 ± 0.0204 | 375 s |
| transformer, bidirectional, **no positional encoding** | 67 718 | 0.8977 ± 0.0139 | 0.8972 ± 0.0138 | 190 s |
| GRU | 54 150 | 0.8899 ± 0.0136 | 0.8908 ± 0.0139 | 105 s |
| transformer, bidirectional | 67 718 | 0.8786 ± 0.0131 | 0.8773 ± 0.0128 | 271 s |
| logistic regression (45 features) | 276 | 0.8293 | 0.8260 | 3 s |
| majority class | 1 | 0.1822 | 0.0514 | — |

Training times are the fastest observed run per variant on 16 CPU cores (no GPU).

**Reading the table.** Every deep model clearly beats the classical baseline and the trivial
floor, so the pipeline works. But the best transformer (90.0 ± 2.0) and the CNN
(91.5 ± 1.1) are **within one standard deviation of each other**: at comparable size and
with ~5.9 k training windows, self-attention does not clearly beat local convolution, and it
costs ~20× more compute.

### 8.2 Data efficiency

| training windows | fraction | CNN macro-F1 | transformer macro-F1 |
|---|---|---|---|
| 296 | 5 % | 0.9021 ± 0.0057 | 0.8314 ± 0.0209 |
| 591 | 10 % | 0.9007 ± 0.0172 | 0.8377 ± 0.0133 |
| 1478 | 25 % | 0.9219 ± 0.0020 | 0.8521 ± 0.0253 |
| 2958 | 50 % | 0.9210 ± 0.0112 | 0.8739 ± 0.0237 |
| 5916 | 100 % | 0.9152 ± 0.0111 | 0.8773 ± 0.0128 |

Two different curves:

* the **CNN is flat** — it reaches 90 % with 296 windows and never changes much. Its
  inductive bias (locality, weight sharing, translation equivariance) is already enough;
* the **transformer improves monotonically**, roughly one point per doubling of data
  (+4.6 points from 5 % to 100 %), but stays 3–7 points behind across the whole range.

We can say that attention is more data-hungry on this task, because the trend is monotone.
We *cannot* say where the curves would cross: extrapolating past 100 % of a dataset we do not
have would be speculation.

### 8.3 Early classification (causal transformer, exact for every prefix)

| sensor time | 0.32 s | 0.64 s | 0.96 s | 1.28 s | 1.60 s | 1.92 s | 2.56 s |
|---|---|---|---|---|---|---|---|
| timesteps | 16 | 32 | 48 | 64 | 80 | 96 | 128 |
| test accuracy | 0.824 | 0.863 | 0.869 | 0.871 | 0.874 | 0.874 | 0.877 |

82 % accuracy from 0.32 s of sensor data; the last 80 % of the window buys 5 points. Because
of the causal mask this is *exact*, not an approximation (proved by
`test_causal_model_prefix_is_exact`). A CNN trained on full windows can be truncated too, but
that is a distribution shift for it, so the comparison is not symmetric and we do not claim
it is.

### 8.4 Ablations: none of the transformer's knobs matter here

| variation | test macro-F1 | Δ vs baseline |
|---|---|---|
| baseline (bidirectional, 4 heads, depth 2, d_model 64) | 0.8773 ± 0.0128 | — |
| no positional encoding | 0.8972 ± 0.0138 | **+2.0** (n.s.) |
| 1 head instead of 4 | 0.8737 ± 0.0169 | −0.4 (n.s.) |
| depth 1 instead of 2 | 0.8665 ± 0.0127 | −1.1 |
| depth 3 instead of 2 | 0.8847 ± 0.0102 | +0.7 (n.s.) |
| **capacity: d_model 128, 8 heads (4× the parameters)** | 0.8863 ± 0.0154 | +0.9 (n.s.) |

"n.s." = the paired difference per seed is smaller than the seed-to-seed spread; with three
seeds none of these effects is statistically separable from noise.

Two consequences worth stating explicitly:

* **The gap is not a capacity artefact.** Quadrupling the parameters (266 502, i.e. 5× the
  CNN) buys ~1 point and roughly triples the training time. The transformer does not lose to
  the CNN because it was too small.
* **Positional encoding did not help** — it surprisingly cost about 2 points (not
  significant, but consistent in two of three seeds). This is consistent with the attention
  analysis in §8.6: a model whose attention is near-uniform and whose readout is mean
  pooling is almost permutation-invariant, and for a 2.56 s activity window the *distribution*
  of sensor values carries most of the class information, not their exact order. It is a
  useful negative result: the textbook argument that PE is necessary assumes a task where
  order matters.

#### Is the causal model's advantage the mask, or the objective?

The causal + anytime model was the best transformer, but it differs from the bidirectional
one in *two* ways. Running the missing cell (causal mask, loss only at the last position)
separates them:

| variant | test macro-F1 | paired Δ |
|---|---|---|
| bidirectional, mean-pool readout | 0.8773 ± 0.0128 | — |
| causal mask, last-position readout | 0.8796 ± 0.0176 | **+0.2 ± 0.9** (nothing) |
| causal mask + anytime loss | 0.9001 ± 0.0204 | **+2.0 ± 1.1** (positive in 3/3 seeds) |

So the gain comes from the **multi-position training objective**, not from causality. The
mechanism is deep supervision: asking the classifier to be correct at 16, 32, … 128 samples
keeps the representation at *every* position class-discriminative, instead of relying on one
global summary at the end. The mask merely restricts what the model may see.

### 8.5 The leakage experiment was inconclusive (and that is worth reporting)

We expected that a window-level validation split (random 15 % of overlapping windows) would
inflate validation accuracy relative to a subject-level split, because neighbouring windows
share half their samples. It did not: validation macro-F1 was 0.961 (window split) versus
0.960 (subject split), and the validation–test gap was 0.071 versus 0.079.

The explanation is a confound: the two splits also differ in *difficulty* (four particular
volunteers versus a random window sample from all seventeen), and that difference is the same
size as the leakage effect we were trying to measure. The honest conclusion is that our
design cannot isolate the leak, which is why we keep the subject-wise split on principle (it
is the only one that measures generalisation to unseen people) without attaching a number to
its benefit.

### 8.6 What the attention learned

Row entropy, normalised so 1.0 = uniform over the visible positions
(`results/attention_stats.json`):

| model | normalised entropy | interpretation |
|---|---|---|
| causal | ≈ 0.78 | non-trivial, mass decays with lag (≈ 4–7× more on the last few samples) |
| bidirectional | ≈ 0.94–0.99 | essentially uniform: the heads never learned to select |

The causal model learned a **recency** profile, which is what a sensor window should look
like. The bidirectional model behaved like "MLP per timestep + average pooling" — using
attention, but not *learning to attend*. That is the most plausible explanation for its
3.8-point deficit against the CNN, and it is a result rather than a bug.

### 8.7 Error analysis

SITTING ↔ STANDING dominates the confusion matrix (≈ 113 sitting windows predicted as
standing, 94 the other way; WALKING and LAYING are near-perfect). Physically sensible: with a
waist-mounted phone those two static postures differ mainly by small trunk-angle changes.

### 8.8 Summary of what the results show

1. **Accuracy.** At matched capacity, attention ties or slightly trails local convolution
   (90.0 ± 2.0 vs 91.5 ± 1.1). No architectural knob we tried changes that.
2. **Cost.** The transformer needs ~20× the training time for that result, and its accuracy
   varies twice as much across seeds.
3. **Data.** The CNN is saturated at 296 windows; the transformer needs far more data than
   this dataset offers before it could catch up.
4. **Where attention does pay off.** One causal model gives an exact accuracy–latency curve
   (82 % at 0.32 s), and it learned a sensible recency profile. The gain it shows over the
   bidirectional model comes from the *anytime objective*, not from the mask (§8.4). The
   mechanism works; on this task and budget its flexibility simply is not converted into
   accuracy.

Full tables: `results/results.md`. Figures: `results/*.png` (vector `.pdf` versions).
Every individual run, with its seed and full configuration, is in `runs/`.

## 9. Runtime

Single run, **16 CPU cores, no GPU**, CPU-only PyTorch (the configuration the project is
graded in):

| model | wall clock | epochs before early stop |
|---|---|---|
| CNN | 22 s | 9 |
| GRU | 158 s | 13 |
| transformer (68 k, d_model 64) | 4.8–7 min | 12–13 |
| transformer, causal + anytime | 7–9 min | 13 |
| logistic regression | 3 s | — |

The full grid (`run_experiment.sh`, experiments E0–E6) takes roughly **6–9 hours** on CPU,
which is why every run is resumable and the results are shipped as JSON. A GPU
(`--device cuda`, or `bash install.sh --cuda`) reduces transformer training by roughly an
order of magnitude, but the CPU numbers above are the ones that matter for reproducing the
submitted results in the SFC VM.

## 10. Limitations and possible extensions

* The dataset is small and clean (30 volunteers, waist-mounted phone, one sampling rate).
  Results do not automatically transfer to other placements or devices.
* The transformer is deliberately small (68 k parameters, 2 layers), and the capacity
  ablation (266 k parameters) did not change the conclusion — but that is still far from a
  modern large pre-trained model, so nothing here rules out that one would win.
* The ablation differences (no positional encoding, 1 head, depth ±1, 4× capacity) are all
  within the seed noise at n = 3. The +2-point effect of removing positional encoding is
  suggestive, not established; 5–10 seeds would settle it.
* The leakage experiment was inconclusive (§8.5): validation difficulty and window overlap
  are confounded, so we cannot quantify the leak, only argue for the subject-wise split on
  principle.
* Attention has quadratic cost in window length: one `32 × 4 heads × 128 × 128` weight
  tensor is 8.4 MB in float32, and several such tensors are alive per layer during
  backpropagation. Doubling the window to 256 samples quadruples that, which is why windows
  are kept short.
* Only one split (4 validation volunteers) is used; a 5-fold subject-wise cross-validation
  would give tighter estimates.
* Fixed-length windows only; a streaming/online implementation is left as future work.

## 11. Use of generative AI

As permitted by the assignment, generative AI tools were used for:

* drafting and debugging parts of the Python implementation (the attention block, the
  training loop, the plotting code);
* proposing the structure of the experiment scripts and this README;
* language editing of the report.

They were **not** used to produce any experimental result: every number in §8 comes from
running the code in this repository, and every run is reproducible from its recorded seed
and configuration. All code was reviewed line by line and can be explained at the defence.

<!-- adjust this section to describe what you actually did -->

## 12. References

* Anguita, D., Ghio, A., Oneto, L., Parra, X., Reyes-Ortiz, J. L. *A Public Domain Dataset
  for Human Activity Recognition Using Smartphones.* ESANN 2013. UCI ML Repository ID 240.
* Vaswani, A. et al. *Attention Is All You Need.* NeurIPS 2017.
* He, K. et al. *Deep Residual Learning for Image Recognition.* CVPR 2016.
* Cho, K. et al. *Learning Phrase Representations using RNN Encoder–Decoder (GRU).* EMNLP 2014.
* Hochreiter, S., Schmidhuber, J. *Long Short-Term Memory.* Neural Computation, 1997.
* Zeng, A. et al. *Are Transformers Effective for Time Series Forecasting?* AAAI 2023.
* Gorishniy, Y. et al. *Revisiting Deep Learning Models for Tabular Data.* NeurIPS 2021.

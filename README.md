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

### Alignment with the SFC lectures

Every component maps onto the course material; the full table is in
[`docs/lecture-mapping.md`](docs/lecture-mapping.md). In short:

* the mechanism, the Q/K/V projections, multi-head concatenation, the residual stream, the
  parallel masked computation and `1/√d_k` all follow the `Transformer.pdf` slides;
* the project uses the **encoder-only** variant, which the last slide explicitly recommends
  for classification ("samotný enkodér je vhodný pro klasifikaci");
* the CNN baseline follows `SFC-02.pdf` (convolution, stride/padding, ReLU, pooling, BN,
  dropout); the GRU follows the same lecture's recurrent part;
* training follows `SFC-01.pdf` (cross-entropy, mini-batches, Adam, epochs, dropout,
  regularisation, early stopping);
* the reporting follows the probability lecture (mean, variance, spread) with a paired
  bootstrap interval and an exact sign-flip test.

**Deliberate deviations, both measured rather than assumed:** the FFN defaults to **GELU**
(used by BERT/GPT) instead of the lecture's **ReLU**, and the norm defaults to **pre-LN**
instead of the original **post-LN**. Both lecture variants are implemented
(`--activation relu`, `--norm post`) and run as ablations, so the choice is justified by data.

## 2. Installation

Developed and tested on Ubuntu 24.04 (WSL2) with Python 3.12 and CPU-only PyTorch; the
installer enforces Python 3.9+ and needs no administrator rights. It has **not yet been run
inside the official SFC VM image** — see §10 for what to check first.

```bash
bash install.sh          # creates .venv, installs CPU PyTorch, downloads data, runs tests
# or, on a machine with an NVIDIA GPU:
bash install.sh --cuda
```

`install.sh` performs, in order:

1. checks `python3 >= 3.9`,
2. creates a local virtual environment in `./.venv` (nothing system-wide); if the VM's
   Python lacks pip/`ensurepip`, it first installs `python3-pip` + `python3*-venv`
   (`--no-apt` disables that),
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

### If the VM has no `python3-venv` or `pip`

Some images ship a Python without `ensurepip`, so `python3 -m venv` fails. `install.sh`
deals with this by itself:

1. if the interpreter has no pip/`ensurepip`, it installs the two system packages it needs
   (`python3-pip` and `python3<version>-venv`) with the package manager — using `sudo` when
   it is not run as root (this is the only step that needs administrator rights);
2. it then creates the venv and installs PyTorch, or installs nothing at all when the
   packages are already importable;
3. if a system package cannot be installed, it falls back to a pip-less venv with
   `--system-site-packages` and reports what it found.

`--no-apt` disables step 1 for machines where touching the system is not allowed. In that
case, or if the automatic install fails, do it once by hand and re-run:

```bash
sudo apt install -y python3-pip python3.14-venv   # normal user; as root, drop `sudo`
bash install.sh --no-apt
```

If an interpreter on the machine already has PyTorch, no installation is needed at all:

```bash
PY=/usr/bin/python3.X bash run_demo.sh
```

## 3. Quick start

```bash
bash run_demo.sh
```

Runs the 32 correctness tests, trains a small causal transformer for 3 epochs on 20 % of the
data (≈ 1–2 min on CPU), and writes example attention figures to `results/demo/`.

Look inside the network, step by step (good preparation for the defence):

```bash
.venv/bin/python src/explain.py --class SITTING --head 1
```

It prints the input, the embedding, the positional vector that was added, the Q/K/V shapes,
the top-5 attended timesteps, the masked-out future, the FFN activations, the readout, and
the final probabilities for one real test window — and saves a 4-panel figure.

Single run, with all options visible:

```bash
.venv/bin/python src/train.py --model transformer --mask causal --anytime-loss --epochs 30
```

Full experiment grid (resumable — already-finished runs are skipped):

```bash
bash run_experiment.sh                 # ~6–9 h on CPU
QUICK=1 bash run_experiment.sh         # tiny smoke version of the whole grid
PLAN=1 QUICK=1 bash run_experiment.sh  # print the resolved plan, train nothing
DEVICE=cuda bash run_experiment.sh     # if a GPU is available
.venv/bin/python src/evaluate.py       # tables + figures in results/
bash run_evaluate.sh                   # tables from runs/main -> results/
bash run_evaluate.sh --runs runs/demo  # inspect a demo run -> results_demo/
bash run_explain.sh --class SITTING    # step through one window of the trained model
bash run_explain.sh --timesteps        # classify from every prefix: the decision over time
```

The grid uses two seed lists: `SEEDS` for the headline comparison (E1) and `SEEDS3` for the
secondary groups (E2–E4, E6–E9). Extending *everything* to five seeds therefore needs both:
`SEEDS="0 1 2 3 4" SEEDS3="0 1 2 3 4" bash run_experiment.sh`.

`QUICK=1` writes to `runs/quick` and `results_quick/`, so a one-seed plumbing test can never
overwrite the full results in `runs/main` and `results/` (it also skips the slow capacity
group). `PLAN=1` prints the resolved output directory, epoch count and seed lists and exits
without training. Both can be overridden explicitly with `OUT=` and `RES=`.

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
| `--pos-encoding` | `sin` | positional encoding: `sin`, `cos` (cosine-only ablation), `learned`, `none` |
| `--activation` | `gelu` | FFN activation: `gelu` (BERT/GPT) or `relu` (the lecture's variant) |
| `--norm` | `pre` | LayerNorm placement: `pre` (modern) or `post` (original paper, lecture slide 15) |
| `--anytime-loss` | off | causal only: also compute the loss at intermediate readout positions |
| `--frac` | `1.0` | fraction of training windows used (data-efficiency experiment) |
| `--val-mode` | `subject` | `subject` = hold out whole volunteers; `window` = random windows (leaky, for the leakage experiment) |
| `--n-val-subjects` | `4` | how many volunteers form the validation set |
| `--verbose` | off | print one line per epoch: train loss, validation accuracy and macro-F1 |
| `--out` | `runs` | where JSON results and checkpoints are written |
| `--device` | `auto` | `auto`, `cpu` or `cuda` |

## 5. Project structure

```
.
├── install.sh                 installation (no root, local venv)
├── run_demo.sh                short demonstration run (~2 min)
├── run_evaluate.sh            rebuild tables and figures from runs/
├── run_explain.sh             step-by-step walkthrough of one window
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
│   ├── explain.py             step-by-step forward pass for one window (for the defence)
│   └── utils.py               seeding, metrics, JSON logging
├── tests/
│   └── test_attention.py      32 correctness tests (attention, masking, data order, inputs, checkpoint stats, odd widths, archive safety)
├── docs/
│   └── lecture-mapping.md     which lecture slide each piece of code implements
├── report/
│   ├── report.pdf             the submitted technical report (4-6 pages)
│   ├── report.tex             its LaTeX source (build: pdflatex report.tex, twice)
│   ├── outline.md             page budget and writing plan
│   └── theory-notes.md        report-ready explanations with all the numbers
├── slides/
│   ├── slides.pdf             3-5 defence slides
│   └── slides.tex             LaTeX source
├── runs/                      per-run JSON logs (shipped) + checkpoints (excluded)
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
| `positional_encoding_modes_are_applied` | every encoding except `none` actually changes the input (regression: `cos` used to be a no-op) |
| `odd_model_width` | `d_model=9` with 3 heads builds and runs; sin/cos tables handle odd widths |
| `gradients_flow` | every Q/K/V/FFN parameter receives a non-zero gradient |
| `attention_is_permutation_equivariant_without_position` | the mechanism is order-blind without PE |
| `causal_model_prefix_is_exact` | a prediction after k samples uses exactly k samples |
| `lecture_variants` | ReLU and post-LN also preserve the causal-prefix guarantee |
| `post_ln_has_no_final_norm` | post-LN consistently has 128 fewer parameters (no final LN) |
| `paired_stats` | the paired test reports a zero-crossing interval for a noisy effect |
| `scaler_uses_only_the_training_subset` | a `frac < 1` run's scaler ignores the excluded windows (regression) |
| `prepare_rejects_invalid_fraction` | `frac` outside (0, 1] raises instead of silently doing something |
| `prefix_length_is_validated` | `forward_prefix(0)` raises instead of reading position −1 (regression) |
| `load_test_uses_given_statistics` | a checkpoint is evaluated with its own mean/std (regression) |
| `safe_extract_rejects_escaping_paths` | a zip entry like `../escaped.txt` is not written outside the destination |
| `forward_positions_rejects_out_of_range` | a negative readout position raises instead of wrapping to the last timestep |
| `summary_features_rejects_invalid_prefix` | the feature extractor validates `k` instead of returning NaNs |
| `cli_rejects_degenerate_training_parameters` | `--epochs 0`, `--patience 0` and `--frac` outside (0,1] are rejected |
| `subject_split_accepts_exactly_enough_subjects` | n_val+2 subjects is exactly enough for a subject-wise split |
| `download_archive_check_detects_truncation` | a truncated cached download is rejected and fetched again |
| `attention_diagnostics_match_the_uniform_baseline` | perfectly uniform attention scores entropy 1.0 and lag ratio 1.0 (calibration) |
| `masking_is_dtype_safe_and_rejects_empty_rows` | float16 masking does not overflow; a query with no allowed key raises |
| `load_checkpoint_requires_explicit_opt_in` | unsafe checkpoint loading needs an explicit flag; corrupt files raise |
| `explain_validates_index_and_head` | the walkthrough rejects negative/out-of-range window and head indices |
| `load_checkpoint_preserves_filesystem_errors` | a missing checkpoint raises `FileNotFoundError`, not a format error |
| `explain_matches_model_probabilities` | the manual walkthrough equals the model for both masks and pre/post-LN |
| `explain_timestep_sweep` | the prefix sweep ends on the full window, never looks ahead, and matches the model |
| `config_signature_detects_differences` | two runs differing only in an omitted setting are not merged |
| `cosine_positional_encoding` | the cosine-only ablation still gives every position a unique vector |

## 7. Experimental protocol

Rules that the whole pipeline follows (and that the report defends):

* **Splits.** The official UCI train/test split is used unchanged; the test set is
  held out until training is complete, then used for the final metrics and the prefix curve
  (no model-selection decision touches it). The official train part is split by **subject**:
  4 of its 21 volunteers become the validation set (~19 % of the windows). Windows overlap
  in time, so a window-level validation split would leak information between train and
  validation — `--val-mode window` exists to *measure* that leak (experiment E3).
* **Preprocessing.** Per-channel mean/std computed from the training windows only, after
  the split, and applied unchanged to validation and test.
* **Model selection.** Early stopping on validation macro-F1; test is never used for any
  decision.
* **Stochasticity.** 3 seeds for every **stochastic** model (transformer, CNN, GRU), and the
  script defaults to the same 3 so a fresh run reproduces this table (more via
  `SEEDS="0 1 2 3 4"`). The two deterministic references — logistic regression (solved once)
  and majority class (a constant) — are run once and reported without a spread. `mean ± std`
  wherever there is a spread; a single stochastic run is never presented as "the result".
* **Fairness.** Same windows, splits and metrics for all models. The three neural models
  additionally share one optimiser budget (AdamW, same epoch cap and patience); logistic
  regression is fitted by scikit-learn's solver with its own convergence criterion and the
  majority baseline has no optimiser at all.
  Parameter counts are reported because exact matching across families is impossible;
  all models have nearly the same size (transformer 68 k, CNN 54 k, GRU 54 k).
* **Metrics.** Accuracy and macro-F1 (equal weight per class), plus per-class recall and a
  confusion matrix.
* **Statistics.** Model differences are reported as a *paired* comparison against the CNN on
  the same seeds: mean difference, 95 % bootstrap interval, and the number of seeds in which
  the transformer was ahead. Because three seeds cannot support a small effect, we also
  report the exact sign-flip p-value and say so explicitly (its minimum with n = 3 is 0.25).
  An interval that spans zero is reported as "not distinguishable", never as a win.
* **Reproducibility.** Each run writes `runs/<variant>__seed<k>.json` with the full
  configuration, per-epoch history, test metrics and the early-classification curve.
  Checkpoints go to `runs/ckpt/`. A stored result is reused only if its **effective**
  configuration (only the settings that can change *that model's* output: the learning rate
  matters for a CNN but not for logistic regression, `d_ff=None` is normalised to
  `2*d_model`) **and** the dataset fingerprint recorded with the result; otherwise the run
  aborts with a list of the differing keys instead of silently mixing protocols. Aggregation
  refuses to average two different configurations, or two different known dataset
  fingerprints, under one id. Caveat, stated plainly: 65 of the 68 records in `runs/main/`
  predate fingerprinting (only the three re-run cosine seeds carry one), so their dataset
  cannot be verified retroactively. They come from the same download (see
  `data/raw/PROVENANCE.txt`), and the evaluator prints how many unverified records it is
  trusting instead of pretending they were checked. The **JSON logs of `runs/main` are part
  of the archive** (~0.5 MB, no checkpoints), so a reader can reproduce every table and
  figure with `bash run_evaluate.sh` without training anything; `results/` additionally
  contains the produced tables and figures.
* **Reproduction check.** Re-running the current code for the CNN and the transformer at
  seed 0 reproduces the stored test predictions and confusion matrices **exactly** (identical
  accuracy and macro-F1); the per-epoch training losses differ only in the fourth decimal
  (~3·10⁻⁴), because PyTorch reduces over CPU threads in a non-deterministic order. The
  reported metrics, not the loss trace, are the reproducible artefact.
* **Input validation.** `frac` must lie in (0, 1]; `forward_prefix(k)` requires
  `1 ≤ k ≤ T` (and `k ≥ 4` for the CNN, which pools twice) and raises instead of silently
  reading the last position.

## 8. Results

All numbers below are on the **official UCI test split** (2947 windows from 9 volunteers
never seen in training). Stochastic models are reported as mean ± standard deviation over
**3 seeds**; the two deterministic references (logistic regression, majority class) are
single runs and appear without a spread. The test is held out until training is complete and
then used for the final metrics and the prefix curve; nothing in the model-selection loop ever
saw it.

### 8.1 Headline comparison (approximately matched capacity)

| model | params | test accuracy | test macro-F1 | train time |
|---|---|---|---|---|
| **1D CNN** | 54 150 | **0.9140 ± 0.0108** | **0.9152 ± 0.0111** | **20 s** |
| transformer, causal + anytime loss | 67 718 | 0.9004 ± 0.0203 | 0.9001 ± 0.0204 | 375 s |
| GRU | 54 150 | 0.8899 ± 0.0136 | 0.8908 ± 0.0139 | 105 s |
| transformer, bidirectional | 67 718 | 0.8786 ± 0.0131 | 0.8773 ± 0.0128 | 271 s |
| logistic regression (45 features) | 276 | 0.8293 | 0.8260 | 3 s |
| majority class | 1 | 0.1822 | 0.0514 | — |

Training times are the fastest observed run per variant on 16 CPU cores (no GPU).

**Reading the table.** Every deep model clearly beats the classical baseline and the trivial
floor, so the pipeline works. But the best transformer (90.0 ± 2.0) and the CNN (91.5 ± 1.1)
are **not separable with three seeds**: the paired difference is −1.5 points with a 95 %
interval of [−4.1, +0.6], i.e. the data cannot detect a difference — which is not evidence
that they are equivalent. The bidirectional variant is clearly behind (−3.8, [−5.6, −2.0]).
At comparable size and with ~5.9 k training windows, self-attention does not clearly beat
local convolution, and it costs ~20× more compute.

### 8.2 Data efficiency

| training windows | fraction | CNN macro-F1 | transformer macro-F1 |
|---|---|---|---|
| 296 | 5 % | 0.9013 ± 0.0061 | 0.8302 ± 0.0201 |
| 591 | 10 % | 0.9010 ± 0.0184 | 0.8360 ± 0.0136 |
| 1478 | 25 % | 0.9209 ± 0.0014 | 0.8485 ± 0.0199 |
| 2957 | 50 % | 0.9217 ± 0.0136 | 0.8740 ± 0.0242 |
| 5916 | 100 % | 0.9152 ± 0.0111 | 0.8773 ± 0.0128 |

Two different curves:

* the **CNN is flat** — it reaches 90 % with 296 windows and never changes much. Its
  inductive bias (locality, weight sharing, translation equivariance) is already enough;
* the **transformer improves monotonically**, roughly one point per doubling of data
  (+4.7 points from 5 % to 100 %), but stays 4–7 points behind across the whole range.

We can say that attention is more data-hungry on this task, because the trend is monotone.
We *cannot* say where the curves would cross: extrapolating past 100 % of a dataset we do not
have would be speculation.

### 8.3 Early classification (causal transformer, exact for every prefix)

| sensor time | 0.32 s | 0.64 s | 0.96 s | 1.28 s | 1.60 s | 1.92 s | 2.56 s |
|---|---|---|---|---|---|---|---|
| timesteps | 16 | 32 | 48 | 64 | 80 | 96 | 128 |
| test accuracy (mean ± std, 3 seeds) | 0.846 ± 0.022 | 0.881 ± 0.019 | 0.890 ± 0.019 | 0.894 ± 0.021 | 0.897 ± 0.020 | 0.898 ± 0.022 | 0.900 ± 0.020 |

85 % accuracy from 0.32 s of sensor data; the last 80 % of the window buys 5 points. These are
three-seed means, the same aggregate that `fig_early_classification` plots (the seed-0 values are 82.4 % and
87.7 %). Because of the causal mask this is *exact*, not an approximation (proved by
`test_causal_model_prefix_is_exact`), and a k-sample prediction computes only k timesteps
(asserted by the same test with a forward hook). The axis is a **sensor-observation budget**,
not a measured inference latency: we did not benchmark wall-clock time per prefix. A CNN trained on full windows can be truncated too, but
that is a distribution shift for it, so the comparison is not symmetric and we do not claim
it is.

### 8.4 Ablations: only depth and the anytime objective matter

Every row is compared with the **default transformer** (bidirectional, GELU, pre-LN, 4 heads,
depth 2, `d_model` 64) on the same seeds. The interval is a 95 % bootstrap CI of the paired
difference; `win` counts the seeds on which the variant beat the default. Full table:
`results/ablations.md`.

| variation | test macro-F1 | Δ vs default transformer [95% CI] | win |
|---|---|---|---|
| causal + anytime loss | 0.9001 ± 0.0204 | **+0.0228 [+0.0142, +0.0285]** | 3/3 |
| no positional encoding | 0.8972 ± 0.0138 | +0.0199 [−0.0045, +0.0450] | 2/3 |
| cosine-only positional encoding | 0.8864 ± 0.0065 | +0.0091 [−0.0063, +0.0302] | 2/3 |
| capacity: `d_model` 128, 8 heads (266 k params, 4.9× the CNN) | 0.8863 ± 0.0154 | +0.0090 [−0.0143, +0.0366] | 2/3 |
| depth 3 | 0.8847 ± 0.0102 | **+0.0074 [+0.0036, +0.0104]** | 3/3 |
| causal mask, loss at the last position only | 0.8796 ± 0.0176 | +0.0023 [−0.0046, +0.0128] | 1/3 |
| FFN activation **ReLU** (the lecture's) | 0.8780 ± 0.0152 | +0.0007 [−0.0053, +0.0082] | 1/3 |
| **default** (GELU, pre-LN, h4, d2, 64) | 0.8773 ± 0.0128 | — | — |
| **post-LN** (the original paper's) | 0.8761 ± 0.0095 | −0.0012 [−0.0130, +0.0081] | 2/3 |
| 1 head instead of 4 | 0.8737 ± 0.0169 | −0.0036 [−0.0179, +0.0072] | 1/3 |
| depth 1 | 0.8665 ± 0.0127 | **−0.0108 [−0.0241, −0.0026]** | 0/3 |

Only three intervals exclude zero: the **anytime objective** (+2.3 points), **depth 3**
(+0.7), and **depth 1** (−1.1). Everything else — nearly five times the CNN's parameters, one head instead
of four, no positional encoding, ReLU vs GELU, pre- vs post-LN — is indistinguishable from
noise with three seeds.

Consequences worth stating explicitly:

* **Capacity does not explain the gap.** Nearly five times the CNN's parameters (266 502 vs
  54 150) buys ~1 point and roughly triples the training time, with an interval that includes
  zero — adding capacity changed nothing measurable, so the deficit is not "too small a
  model".
* **Heads are redundant here.** One head performs like four. This matches the near-uniform
  attention measured in §8.6.
* **Positional encoding does not matter much here.** Sinusoidal 0.877 ± 0.013, cosine-only
  0.886 ± 0.007, none 0.897 ± 0.014: every pairwise interval includes zero, so the three are
  indistinguishable with three seeds. Removing position information entirely is not worse,
  which is consistent with the attention analysis: a model whose attention is near-uniform and whose readout is
  mean pooling is almost permutation-invariant, and for a 2.56 s activity window the
  *distribution* of sensor values carries most of the class signal. Useful negative result:
  the textbook argument that PE is necessary assumes a task where order matters.
* **The lecture's variants are equivalent to ours.** ReLU ≈ GELU (+0.07) and post-LN ≈ pre-LN
  (−0.12), so defaulting to the modern choices did not flatter the model. (Post-LN happens to
  have the smallest seed spread of all variants, 0.0095 vs 0.0128, though a slightly lower
  mean — a nice detail to mention, not a claim to build on with n = 3.)
* **Depth is the only structural knob with a consistent effect.** One layer is worse on all
  three seeds (interval excludes zero), three layers marginally better on all three — though
  with n = 3 neither can be called statistically significant (see §7).

#### Is the causal model's advantage the mask, or the objective?

The causal + anytime model was the best transformer, but it differs from the bidirectional
one in *two* ways. The row "causal mask, loss at the last position only" separates them:

* causality alone: **+0.23 points [−0.46, +1.28]** — nothing;
* the anytime objective on top of causality: **+2.28 points [+1.42, +2.85]** — the entire gain.

So the improvement comes from the **multi-position training objective**, not from the mask.
The mechanism is deep supervision: asking the classifier to be correct at 16, 32, … 128 samples
keeps the representation at *every* position class-discriminative instead of relying on one
global summary at the end. The mask merely restricts what the model may see.

### 8.5 The leakage experiment was inconclusive (and that is worth reporting)

We expected that a window-level validation split (random 15 % of overlapping windows) would
inflate validation accuracy relative to a subject-level split, because neighbouring windows
share half their samples. It did not: validation macro-F1 was 0.961 (window split) versus
0.960 (subject split), and the mean validation–test gap was 0.071 (window) versus 0.083 (subject).

The explanation is a confound: the two splits also differ in *difficulty* (four particular
volunteers versus a random window sample from all seventeen), and that difference is the same
size as the leakage effect we were trying to measure. The honest conclusion is that our
design cannot isolate the leak, which is why we keep the subject-wise split on principle (it
is the only one that measures generalisation to unseen people) without attaching a number to
its benefit.

### 8.6 What the attention learned

Statistics are computed over the **whole test split** (2947 windows, all nine held-out
volunteers) and compared with the exact uniform baseline for each mask
(`results/attention_stats_causal.json`, `..._bidirectional.json`):

| model | entropy (1.0 = uniform) | self-attention vs chance | weight at lag 0 vs uniform | mean at lags ≥ 64 |
|---|---|---|---|---|
| causal | 0.77–0.84 | 1.17–1.42× | 1.14–1.34× | 0.43–0.74× |
| bidirectional | 0.80–0.87 | 0.85–1.02× | 0.85–1.02× | 0.85–1.08× |

Both encoders are only **mildly selective** (15–23 % below the maximum entropy), so the
earlier claim that the causal model "learned to attend" while the bidirectional one did not
is not supported. What does differ is the lag profile: the causal heads put 1.1–1.3× the
uniform weight on the first few timesteps and 0.4–0.7× on lags beyond 64 — a weak recency
bias — while the bidirectional heads are flat within about 15 %. So a recency preference is
learned, but weakly, and neither encoder has a pronounced temporal structure. That is
consistent with the positional-encoding ablation and is the most plausible explanation for
why the transformer trails the CNN: it behaves closer to a per-timestep MLP with weighted
average pooling than to a model that learns *where* to look.

A first version of this analysis averaged the first 512 test windows (subjects 2 and 4 only),
normalised causal entropy by log T instead of log(i+1), and read the diagonal after dropping
row 0. All three are corrected in `src/visualize.py`.

### 8.7 Error analysis

SITTING ↔ STANDING dominates the confusion matrix. For the CNN (seed 0) it accounts for 113
sitting→standing and 94 standing→sitting errors; the figure shows the **causal+anytime
transformer** instead, where the same pair contributes 106 errors in each direction. WALKING
and LAYING are near-perfect either way. Physically sensible: with a waist-mounted phone those
two static postures differ mainly by small trunk-angle changes.

### 8.8 Summary of what the results show

1. **Accuracy.** At matched capacity, attention ties or slightly trails local convolution
   (90.0 ± 2.0 vs 91.5 ± 1.1). No knob we tried closes that gap: nearly five times the CNN's
   parameters, one head
   instead of four, and the lecture's ReLU/post-LN all land within noise. The largest
   architectural effect is the anytime objective (+2.3, 3/3 seeds); the three position
   encodings are indistinguishable from one another (§8.4).
2. **Cost.** The transformer needs ~20× the training time for that result, and its accuracy
   varies twice as much across seeds.
3. **Data.** The CNN is saturated at 296 windows; the transformer needs far more data than
   this dataset offers before it could catch up.
4. **Where attention does pay off.** One causal model gives an exact
   accuracy-versus-observation-budget curve (85 % at 0.32 s of sensor data; this is observed
   sensor time, not a measured compute latency). The gain it shows over the bidirectional model comes from the *anytime
   objective*, not from the mask (§8.4). The mechanism works; on this task and budget its
   flexibility simply is not converted into accuracy.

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

The full grid (`run_experiment.sh`, experiments E0–E9) takes roughly **6–9 hours** on CPU,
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
* The ablation differences (no positional encoding, 1 head, depth ±1, the wider model) are all
  within the seed noise at n = 3. The +2-point effect of removing positional encoding is
  suggestive, not established. More seeds would narrow the intervals — even five pairs give a
  minimum two-sided exact p of 0.0625 — but they would not by themselves establish that two
  variants are equivalent: that needs a pre-specified margin and a power analysis. We
  therefore report intervals and seed counts rather than verdicts.
* The leakage experiment was inconclusive (§8.5): validation difficulty and window overlap
  are confounded, so we cannot quantify the leak, only argue for the subject-wise split on
  principle.
* The project was never executed inside the official SFC VM image. Everything is CPU-only,
  uses a local virtual environment and needs no root, but two things should be checked there
  first: the Python version (3.9+ required) and outbound access to PyPI and to the UCI
  dataset URL.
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


## 12. Building the report and the slides

Both are LaTeX and need only `pdflatex` (part of TeX Live; no extra packages beyond the
standard ones):

```bash
cd report  && pdflatex report.tex && pdflatex report.tex   # twice: cross-references
cd slides  && pdflatex slides.tex
```

Before submitting, edit the three macros at the top of `report/report.tex`
(`\studentname`, `\studentlogin`, `\variant`) and the two at the top of
`slides/slides.tex`. The figures are pulled directly from `results/`, so re-running
`src/evaluate.py` and rebuilding the report keeps text and figures consistent.

## 13. References

* Anguita, D., Ghio, A., Oneto, L., Parra, X., Reyes-Ortiz, J. L. *A Public Domain Dataset
  for Human Activity Recognition Using Smartphones.* ESANN 2013. UCI ML Repository ID 240.
* Vaswani, A. et al. *Attention Is All You Need.* NeurIPS 2017.
* He, K. et al. *Deep Residual Learning for Image Recognition.* CVPR 2016.
* Cho, K. et al. *Learning Phrase Representations using RNN Encoder–Decoder (GRU).* EMNLP 2014.
* Hochreiter, S., Schmidhuber, J. *Long Short-Term Memory.* Neural Computation, 1997.
* Zeng, A. et al. *Are Transformers Effective for Time Series Forecasting?* AAAI 2023.
* Gorishniy, Y. et al. *Revisiting Deep Learning Models for Tabular Data.* NeurIPS 2021.

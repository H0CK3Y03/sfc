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
* **Stochasticity.** 5 seeds for the headline comparison, 3 for secondary experiments,
  `mean ± std` always reported; a single run is never presented as "the result".
* **Fairness.** Same windows, same optimiser budget, same metrics for all models.
  Parameter counts are reported because exact matching across families is impossible;
  all models have nearly the same size (transformer 68 k, CNN 54 k, GRU 54 k).
* **Metrics.** Accuracy and macro-F1 (equal weight per class), plus per-class recall and a
  confusion matrix.
* **Reproducibility.** Each run writes `runs/<variant>__seed<k>.json` with the full
  configuration, per-epoch history, test metrics and the early-classification curve.
  Checkpoints go to `runs/ckpt/`.

## 8. Results

Measured on the official UCI test split (2947 windows from 9 volunteers never seen in
training). Mean ± standard deviation over **3 seeds**; the test set was evaluated once per
run. (`run_experiment.sh` runs 5 seeds for the headline comparison; the shipped numbers use
seeds 0–2, which are already enough to see that the differences are of the same size as the
seed noise.)

| model | params | test accuracy | test macro-F1 | train time |
|---|---|---|---|---|
| **1D CNN** | 54 150 | **0.9140 ± 0.0108** | **0.9152 ± 0.0111** | **22 s** |
| **Transformer, causal + anytime loss** | 67 718 | 0.9004 ± 0.0203 | 0.9001 ± 0.0204 | 502 s |
| GRU | 54 150 | 0.8899 ± 0.0136 | 0.8908 ± 0.0139 | 158 s |
| Transformer, bidirectional | 67 718 | 0.8786 ± 0.0131 | 0.8773 ± 0.0128 | 542 s |
| Logistic regression (45 features) | 276 | 0.8293 | 0.8260 | 3 s |
| Majority class | 1 | 0.1822 | 0.0514 | — |

Training times are the fastest observed run per variant on 16 CPU cores (no GPU); several
runs shared the machine, so they are indicative rather than benchmark-grade.

**What the numbers say**

1. Every deep model clearly beats the classical baseline (82.6 %) and the majority floor
   (18.2 %), so the pipeline is working.
2. The CNN (91.5 ± 1.1) and the best transformer (90.0 ± 2.0) are **within one standard
   deviation of each other**. At approximately matched capacity (54 k vs 68 k parameters)
   and with ~5.9 k training windows, self-attention does **not** clearly beat local
   convolution — it merely matches it.
3. The price of matching is visible in the last column: ~22 s versus ~8 min, i.e. roughly
   **20× more compute**, and the transformer is also less stable across seeds
   (± 2.0 vs ± 1.1 F1 points).
4. The **causal + anytime** transformer is the stronger of the two transformer variants
   (90.0 vs 87.7), even though it is restricted to seeing the past. Training one classifier
   at several readout positions acts as a regulariser and yields the early-classification
   curve below for free.
5. Errors concentrate in **SITTING ↔ STANDING** (`fig_confusion`): a waist-mounted phone
   cannot easily separate those two static postures. WALKING and LAYING are nearly perfect.
6. Validation macro-F1 sits ~7 points above test F1 for every model. The four validation
   volunteers are simply easier than the nine test volunteers, which means early stopping
   is noisier than the test numbers suggest (see Limitations).

### Early classification (causal transformer, seed 0)

| sensor time used | 320 ms | 640 ms | 960 ms | 1280 ms | 1600 ms | 1920 ms | 2560 ms |
|---|---|---|---|---|---|---|---|
| timesteps | 16 | 32 | 48 | 64 | 80 | 96 | 128 |
| test accuracy | 0.824 | 0.863 | 0.869 | 0.871 | 0.874 | 0.874 | 0.877 |

One causal model covers the whole latency–accuracy trade-off: **82 % accuracy from 0.32 s
of sensor data**, 88 % from the full 2.56 s window. A CNN or GRU trained on full windows
has to be truncated at test time and suffers a distribution shift; the causal transformer
was trained under exactly the condition it is evaluated in.

### What the attention learned

`results/attention_stats.json` (row entropy: 1.0 = uniform, 0.0 = one-hot):

* causal model: normalised entropy **0.78**, with monotone decay by lag — heads put
  ~4–7× more weight on the last few samples than on distant ones. A learned
  *recency* profile, which is what a sensor window should look like.
* bidirectional model: entropy **0.94–0.99**, i.e. almost uniform attention. With this
  little data it never learned to select, and behaves like "MLP per timestep + average
  pooling". This is the honest explanation for why it trails the CNN.

Full tables: `results/results.md`. Figures: `results/*.png` (vector versions `.pdf`).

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

The full grid (`run_experiment.sh`, 5 seeds, experiments E0–E4) takes roughly **5–8 hours**
on CPU, which is why every run is resumable and the results are shipped as JSON. A GPU
(`--device cuda`, or `bash install.sh --cuda`) reduces transformer training by roughly an
order of magnitude, but the CPU numbers above are the ones that matter for reproducing the
submitted results in the SFC VM.

## 10. Limitations and possible extensions

* The dataset is small and clean (30 volunteers, waist-mounted phone, one sampling rate).
  Results do not automatically transfer to other placements or devices.
* The transformer is deliberately tiny (68 k parameters, 2 layers). The comparison says
  nothing about whether a large pre-trained model would win.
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

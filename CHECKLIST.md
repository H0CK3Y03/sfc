# Assignment checklist — requirement → where it is satisfied

Variant 5: *"Attention nebo transformer. Aplikace ideálně mimo klasické generování textu
pomocí velkých jazykových modelů, například klasifikace sekvencí, predikce časových řad
nebo zpracování strukturovaných dat."*

Our choice: **sequence classification** (inertial-sensor activity recognition), with the
transformer implemented by hand and compared against three baselines.

---

## Topic and project type

| requirement | where |
|---|---|
| topic 5: attention/transformer **outside text generation** | 6-class classification of 128×9 sensor windows |
| clearly formulated goal / question to answer | `README.md` §intro; `report/outline.md` §1 |
| variant 1 — mechanism visible in own source code | `src/attention.py` (Q/K/V, scaling, softmax, heads, masking, PE) |
| variant 2 — practical application | `src/data.py`, `src/train.py`, `src/models.py` |
| variant 3 — comparison under comparable conditions | `run_experiment.sh` (E1–E5), `src/evaluate.py` |
| reference solution for comparison | CNN, GRU, logistic regression, majority class |
| own contribution is identifiable | hand-written attention + anytime objective + causal early classification + leakage experiment |

## Implementation and reproducibility

| requirement | where |
|---|---|
| program is functional and runnable | `install.sh`, `run_demo.sh` |
| own implementation of the studied mechanism | `src/attention.py`, ~40 lines of real code |
| existing implementation used only as reference, and marked | `torch.nn.MultiheadAttention` in `tests/test_attention.py` only |
| verification of correctness | 8 tests, incl. numerical equality with PyTorch |
| input data and parameters can be set/loaded | `src/train.py --help` (25 parameters) |
| progress/results displayed clearly | `results/*.png`, `runs/*.json`, console summary |
| step-by-step inspection of the algorithm | `src/explain.py` (prints every intermediate for one window), attention maps (`src/visualize.py`), `describe_shapes()` |
| change of important parameters | `--d-model --n-heads --depth --mask --pos-encoding --frac ...` |
| convergence observable | `fig_training_curves`, per-epoch history in every JSON |
| repetition with different initial conditions | 5 seeds (E1), 3 seeds (E2–E5), mean ± std |
| seed can be set and is recorded | `--seed`, stored in every JSON |
| exact installation procedure | `README.md` §2, `install.sh` |
| no administrator rights needed | local `.venv`, nothing system-wide |
| at least one ready-to-run demo command | `bash run_demo.sh` |
| shortened experiment variant | `QUICK=1 bash run_experiment.sh`, demo is ~2 min |
| data downloaded automatically, source documented | `data/download.py`, sha256 recorded in `PROVENANCE.txt` |
| Python (as required) | Python 3.10+, PyTorch |
| runs in the SFC Ubuntu VM | CPU-only PyTorch wheel, no GPU required |
| libraries cited | `README.md` §12, `requirements.txt` |

## Experimental evaluation

| requirement | where |
|---|---|
| pre-defined metric | macro-F1 (selection and ranking), accuracy, per-class recall |
| correct train/validation/test separation | subject-wise split; official test untouched until the end |
| test data never used for model selection | early stopping on validation only; test evaluated once |
| test used only for final evaluation | `src/train.py` (single final call) |
| stochastic methods: not just the best run | mean ± std over 5 seeds in `results/results.md` |
| roughly fair comparison | same windows, same optimiser budget, same metrics, similar parameter counts (68 k / 54 k / 54 k) |
| important experiment parameters stated | every JSON contains the full config; `README.md` §4 |
| statistical treatment of stochastic results | paired bootstrap interval + exact sign-flip test (`utils.paired_stats`, `results/stats.json`); the limitation of n = 3 is stated |
| alignment with the course lectures | `docs/lecture-mapping.md` maps every lecture slide to the code; the two lecture variants (ReLU, post-LN) are implemented and ablated |
| discussion of limitations | `README.md` §10, `report/outline.md` §7 |
| not merely "a library called on standard data" | own attention, own experiment design, ablation of PE / heads / depth, leakage study |

## Deliverables

| requirement | status |
|---|---|
| source code | ✅ |
| configuration files | ✅ `requirements.txt`, JSON run configs |
| install + run scripts | ✅ `install.sh`, `run_demo.sh`, `run_experiment.sh` |
| README with exact steps | ✅ |
| technical report PDF, 4–6 pages | ✅ `report/report.pdf` (6 pages, main text ~4.5 before references; source `report.tex`) |
| name `5-<login>.zip` | ✅ `make_submission.sh <login>` |
| no oversized data/models in the archive | ✅ exclusions in `make_submission.sh` |
| trained model, if training is long | ✅ `models/har_causal_transformer.pt` + the exact command in `models/README.md` |
| presentation, 3–5 slides | ✅ `slides/slides.pdf` (title + 4 content slides; source `slides.tex`) |
| oral defence | ⬜ yours: rehearse with `src/explain.py` open and the question list in `report/outline.md` |
| statement about generative-AI use | ✅ in `report/report.pdf` §*Use of generative AI* and in the README |

## Still to do before submission

1. ~~Run the full grid~~ — done: **65 runs** in `runs/main/` (E0–E8, 3 seeds: headline, data
   efficiency, leakage, ablations, capacity, mask-vs-objective, ReLU/post-LN). Re-run with
   `bash run_experiment.sh` only if you add seeds.
2. **Put your name and login** in `report/report.tex` and `slides/slides.tex`, then rebuild
   both PDFs (see README §12).
3. Read the report critically and adjust it to your own voice — you must be able to defend
   every sentence.
4. Rehearse the 3-minute talk; the question list is in `report/outline.md`.
5. `bash make_submission.sh <login>` and check the archive listing (it must contain
   `report/report.pdf`).

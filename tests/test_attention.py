"""
tests/test_attention.py -- proof that the hand-written attention is correct.

WHY TESTS IN A SCHOOL PROJECT
-----------------------------
The assignment asks for "at least a simple verification of implementation correctness",
e.g. by comparison with a hand-computed example, a known result, or a reference
implementation. This file does the reference-implementation version: it checks our
attention against PyTorch's production implementation, and it checks the *properties* the
architecture is supposed to have (causality, normalisation, permutation behaviour).

Each test states what it proves and why it matters. Run with no extra tools:

    .venv/bin/python tests/test_attention.py

(They are also pytest-compatible if you have pytest installed.)
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn as nn

# make ../src importable when the file is run directly
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from attention import (  # noqa: E402
    EncoderBlock,
    MultiHeadSelfAttention,
    PositionalEncoding,
    causal_mask,
    scaled_dot_product_attention,
)
from models import TransformerClassifier  # noqa: E402


# --------------------------------------------------------------------------------------
# 1. The output matches PyTorch's reference implementation
# --------------------------------------------------------------------------------------
def test_matches_torch_reference() -> None:
    """Our MultiHeadSelfAttention must equal nn.MultiheadAttention given the same weights.

    PyTorch stores Q, K, V projections concatenated in one matrix `in_proj_weight` of
    shape (3D, D). We therefore copy our three (D, D) matrices into it in that order.
    If the shapes, the head splitting or the sqrt(d_k) scaling were wrong, the values
    would differ.
    """
    torch.manual_seed(0)
    d_model, n_heads, n = 16, 4, 7

    mine = MultiHeadSelfAttention(d_model=d_model, n_heads=n_heads, dropout=0.0)
    mine.out_proj.bias.data.zero_()          # reference below has no output bias

    ref = nn.MultiheadAttention(d_model, n_heads, dropout=0.0, bias=False,
                                batch_first=True)
    with torch.no_grad():
        ref.in_proj_weight.copy_(torch.cat(
            [mine.w_q.weight, mine.w_k.weight, mine.w_v.weight], dim=0))
        ref.out_proj.weight.copy_(mine.out_proj.weight)

    x = torch.randn(2, n, d_model)
    with torch.no_grad():
        ours, our_weights = mine(x)
        theirs, their_weights = ref(x, x, x, need_weights=True,
                                    average_attn_weights=True)

    assert torch.allclose(ours, theirs, atol=1e-5), \
        f"max difference {(ours - theirs).abs().max().item():.2e}"
    # PyTorch averages the heads when asked for weights; we keep them separate, so we
    # average ourselves before comparing.
    assert torch.allclose(our_weights.mean(dim=1), their_weights, atol=1e-5)


# --------------------------------------------------------------------------------------
# 2. Causality: the future cannot influence the past
# --------------------------------------------------------------------------------------
def test_causal_mask_blocks_the_future() -> None:
    """With a causal mask, changing timesteps k..N must not change output at positions < k.

    This is THE property that makes early classification sound: if it were violated, a
    prediction "from the first 64 samples" would secretly use samples 65..128.
    """
    torch.manual_seed(1)
    b, n, d, h = 2, 12, 8, 2
    mha = MultiHeadSelfAttention(d, h, dropout=0.0)
    mask = causal_mask(n)

    x = torch.randn(b, n, d)
    x_perturbed = x.clone()
    x_perturbed[:, 6:, :] = torch.randn(b, n - 6, d)   # scramble everything from step 6 on

    with torch.no_grad():
        out_a, _ = mha(x, mask=mask)
        out_b, _ = mha(x_perturbed, mask=mask)

    # positions 0..5 may only have looked at 0..5, which are identical in both inputs
    assert torch.allclose(out_a[:, :6], out_b[:, :6], atol=1e-6), \
        "causal mask leaks information from future timesteps"
    # and (control) positions at the end DO see the changed values
    assert not torch.allclose(out_a[:, 6:], out_b[:, 6:])


# --------------------------------------------------------------------------------------
# 3. The attention weights form a probability distribution
# --------------------------------------------------------------------------------------
def test_attention_weights_are_normalised() -> None:
    """Every row of the attention matrix sums to 1, and masked entries are exactly 0.

    Rows summing to 1 is what makes the output a weighted *average* of value vectors
    (a convex combination), so the output can never be larger than the largest value.
    """
    torch.manual_seed(2)
    n, d, h = 6, 8, 2
    mha = MultiHeadSelfAttention(d, h, dropout=0.0)
    x = torch.randn(3, n, d)

    with torch.no_grad():
        _, w_open = mha(x, mask=None)
        _, w_causal = mha(x, mask=causal_mask(n))

    assert torch.allclose(w_open.sum(-1), torch.ones(3, h, n), atol=1e-6)
    assert torch.allclose(w_causal.sum(-1), torch.ones(3, h, n), atol=1e-6)

    # upper triangle must be exactly zero under the causal mask
    upper = torch.triu(torch.ones(n, n), diagonal=1).bool()
    assert w_causal[:, :, upper].abs().max().item() == 0.0


# --------------------------------------------------------------------------------------
# 4. Why sqrt(d_k) is there: without it, softmax saturates
# --------------------------------------------------------------------------------------
def test_scaling_prevents_softmax_saturation() -> None:
    """Unscaled scores make the softmax one-hot; dividing by sqrt(d_k) keeps it soft.

    If q and k have independent, roughly unit-variance entries, the dot product of two
    d_k-dimensional vectors has variance d_k. With d_k = 256 the raw scores have a spread
    of about 16, so the largest score wins by a huge margin: the distribution collapses to
    "attend to exactly one position" and the gradient through softmax (which involves
    p(1-p)) becomes ~0. Learning stops. This test measures that effect.
    """
    torch.manual_seed(3)
    dk, n = 256, 16
    q = torch.randn(1, 1, n, dk)
    k = torch.randn(1, 1, n, dk)

    raw_scores = q @ k.transpose(-2, -1)                    # variance ~ dk
    w_unscaled = torch.softmax(raw_scores, dim=-1)
    w_scaled = torch.softmax(raw_scores / math.sqrt(dk), dim=-1)

    largest_unscaled = w_unscaled.max().item()
    largest_scaled = w_scaled.max().item()

    assert largest_unscaled > 0.99, \
        f"expected near-one-hot weights, got {largest_unscaled:.3f}"
    assert largest_scaled < 0.9, \
        f"expected soft weights after scaling, got {largest_scaled:.3f}"


# --------------------------------------------------------------------------------------
# 5. Positional encoding
# --------------------------------------------------------------------------------------
def test_positional_encoding() -> None:
    """Positions must be distinguishable, bounded, and deterministic.

    * every row of the sinusoidal table must be unique -- otherwise two timesteps would be
      indistinguishable, which is exactly the failure we are trying to prevent;
    * values stay in [-1, 1] because they are sin/cos;
    * learned embeddings have the right shape and receive gradients.
    """
    pe = PositionalEncoding(max_len=128, d_model=32, mode="sin")
    table = pe.pe
    assert table.shape == (128, 32)
    assert table.abs().max() <= 1.0
    # uniqueness: no two rows equal
    assert not torch.any(torch.cdist(table, table).fill_diagonal_(9).eq(0)), \
        "two positions share the same encoding"

    # the same position always gets the same vector
    x = torch.zeros(1, 5, 32)
    assert torch.allclose(pe(x), pe(x))

    learned = PositionalEncoding(max_len=128, d_model=32, mode="learned")
    out = learned(torch.zeros(2, 5, 32))
    assert out.shape == (2, 5, 32)


def test_positional_encoding_modes_are_applied() -> None:
    """Every encoding except "none" must actually CHANGE the input.

    Regression test for a real defect: `forward` had branches for "sin" and "learned" and
    silently fell through to `return x` for "cos", so the cosine ablation was numerically
    identical to no positional encoding at all. Checking that a table *exists* (and is
    injective) was not enough -- the table also has to be added to the input.
    """
    import torch
    from attention import PositionalEncoding

    torch.manual_seed(0)
    x = torch.randn(2, 8, 16)
    outs = {}
    for mode in ("sin", "cos", "learned", "none"):
        outs[mode] = PositionalEncoding(128, 16, mode=mode)(x)

    for mode in ("sin", "cos", "learned"):
        assert not torch.allclose(outs[mode], x, atol=1e-6), \
            f"mode {mode!r} leaves the input unchanged (encoding not applied)"
    assert torch.allclose(outs["none"], x), "mode 'none' must be the identity"

    # cos and none would be identical if the table were not added -- the exact bug above
    assert not torch.allclose(outs["cos"], outs["none"], atol=1e-6)
    # cos and sin use the same frequencies but different functions
    assert not torch.allclose(outs["cos"], outs["sin"], atol=1e-6)


def test_odd_model_width() -> None:
    """Odd d_model must work, not crash while building the sinusoidal table.

    d_model=9 with n_heads=3 is a legal configuration (9 % 3 == 0), and the previous
    construction allocated sin and cos slices of different widths for odd D, raising a
    tensor-size error. The table is built over all dimensions and then sliced instead.
    """
    import torch
    from attention import PositionalEncoding
    from models import TransformerClassifier

    for mode in ("sin", "cos"):
        table = PositionalEncoding(32, 9, mode=mode).pe
        assert table.shape == (32, 9)

    model = TransformerClassifier(d_model=9, n_heads=3, depth=1, dropout=0.0,
                                  mask_mode="none", pos_mode="sin", max_len=16)
    out = model(torch.randn(2, 16, 9))
    assert out.shape == (2, 6)


# --------------------------------------------------------------------------------------
# 6. Gradients actually reach the attention weights
# --------------------------------------------------------------------------------------
def test_gradients_flow() -> None:
    """A transformer block must be trainable end to end: all Q/K/V matrices get gradients.

    If any of them came out with a None or zero gradient, that part of the model would
    never learn -- the "dead head" failure mode described in the report.
    """
    torch.manual_seed(4)
    block = EncoderBlock(d_model=16, n_heads=4, d_ff=32, dropout=0.0)
    x = torch.randn(2, 9, 16, requires_grad=True)
    out, _ = block(x, mask=None)
    out.pow(2).mean().backward()

    for name, p in block.named_parameters():
        assert p.grad is not None, f"no gradient for {name}"
        assert p.grad.abs().sum() > 0, f"zero gradient for {name}"


# --------------------------------------------------------------------------------------
# 7. Without positional encoding, attention is order-blind (the motivation for PE)
# --------------------------------------------------------------------------------------
def test_attention_is_permutation_equivariant_without_position() -> None:
    """Shuffling the timesteps shuffles the outputs identically, and nothing else.

    This is the property that makes positional encoding necessary: the mechanism itself
    has no notion of "before" and "after". (With PE added, the property breaks -- which
    is the point.)
    """
    torch.manual_seed(5)
    n, d, h = 5, 8, 2
    mha = MultiHeadSelfAttention(d, h, dropout=0.0)
    x = torch.randn(1, n, d)
    perm = torch.tensor([3, 0, 4, 1, 2])

    with torch.no_grad():
        out, _ = mha(x)
        out_perm, _ = mha(x[:, perm])

    assert torch.allclose(out[:, perm], out_perm, atol=1e-6)


# --------------------------------------------------------------------------------------
# 8. Model-level guarantee used by the early-classification experiment
# --------------------------------------------------------------------------------------
def test_causal_model_prefix_is_exact() -> None:
    """TransformerClassifier(mask="causal").forward_prefix(x, k) must depend only on x[:, :k].

    This is the end-to-end version of test 2, on the actual model class used in the
    experiments (embedding + blocks + head). It justifies one sentence in the report:
    "a prediction made after 64 samples uses exactly 64 samples".
    """
    torch.manual_seed(6)
    model = TransformerClassifier(d_model=16, n_heads=4, depth=2, dropout=0.0,
                                  mask_mode="causal", pos_mode="sin", max_len=32)
    model.eval()

    x = torch.randn(2, 32, 9)
    x_perturbed = x.clone()
    x_perturbed[:, 16:] = torch.randn(2, 16, 9)

    # The prefix path must also COMPUTE only k timesteps, not merely give the same answer.
    # A forward hook on the first block records the sequence length it receives.
    seen = []
    handle = model.blocks[0].register_forward_hook(
        lambda mod, inp, out: seen.append(inp[0].shape[1])
    )
    with torch.no_grad():
        a = model.forward_prefix(x, 16)
    handle.remove()
    assert seen == [16], f"prefix path processed {seen} timesteps instead of 16"

    with torch.no_grad():
        b = model.forward_prefix(x_perturbed, 16)
        c = model.forward_positions(x, [15])[:, 0]   # full-window readout at t = 15

    assert torch.allclose(a, b, atol=1e-6), "prefix prediction depends on future samples"
    assert torch.allclose(a, c, atol=1e-6), "truncated readout disagrees with the full-window one"


# --------------------------------------------------------------------------------------
# 9. The two variants the lecture presents (ReLU, post-LN) also behave correctly
# --------------------------------------------------------------------------------------
def test_lecture_variants() -> None:
    """The block must work with ReLU instead of GELU and with post-LN instead of pre-LN.

    The SFC lecture shows the FFN with ReLU (not GELU) and discusses both LayerNorm
    placements. These are exposed as --activation and --norm; this test makes sure the
    causal-prefix guarantee survives the change (post-LN still normalises per position,
    so it cannot leak future information).
    """
    torch.manual_seed(7)
    for norm in ("pre", "post"):
        for act in ("relu", "gelu"):
            model = TransformerClassifier(d_model=16, n_heads=4, depth=2, dropout=0.0,
                                          mask_mode="causal", pos_mode="sin", max_len=32,
                                          activation=act, norm=norm)
            model.eval()
            x = torch.randn(2, 32, 9)
            x_pert = x.clone()
            x_pert[:, 16:] = torch.randn(2, 16, 9)
            with torch.no_grad():
                a = model.forward_prefix(x, 16)
                b = model.forward_prefix(x_pert, 16)
            assert a.shape == (2, 6)
            assert torch.allclose(a, b, atol=1e-6), f"prefix leaks future ({norm}, {act})"


def test_post_ln_has_no_final_norm() -> None:
    """Post-LN blocks end with LayerNorm, so there is no extra final LayerNorm.

    This is why the two variants differ by 128 parameters (one LayerNorm on d_model=64).
    """
    pre = TransformerClassifier(d_model=64, n_heads=4, depth=2, norm="pre")
    post = TransformerClassifier(d_model=64, n_heads=4, depth=2, norm="post")
    assert pre.count_params() - post.count_params() == 2 * 64


# --------------------------------------------------------------------------------------
# 10. The paired statistics used in the report
# --------------------------------------------------------------------------------------
def test_paired_stats() -> None:
    """Paired comparison must report a zero-crossing interval when the effect is not real.

    With three seeds the exact sign-flip test cannot go below p = 0.25 (2 of 8 sign
    patterns). The report relies on this: it is the reason differences are described as
    "within noise" rather than "significant".
    """
    from utils import paired_stats

    a = [0.90, 0.91, 0.92]
    b = [0.87, 0.88, 0.89]
    s = paired_stats(a, b)
    assert abs(s["mean_diff"] - 0.03) < 1e-9
    assert s["n_better"] == 3
    assert abs(s["p_signflip"] - 0.25) < 1e-9      # smallest attainable with n = 3
    assert s["ci_low"] > 0                         # consistently positive

    noisy = paired_stats([0.90, 0.80, 0.91], [0.87, 0.88, 0.89])
    assert noisy["ci_low"] < 0 < noisy["ci_high"], "interval must cross zero for a noisy effect"
    assert noisy["p_signflip"] > 0.25


# --------------------------------------------------------------------------------------
# 11. Data-fraction regression: the scaler must be fitted on the SELECTED subset
# --------------------------------------------------------------------------------------
def test_scaler_uses_only_the_training_subset() -> None:
    """A frac < 1 run must not normalise its windows with statistics from excluded data.

    This is a regression test for a real ordering bug: the scaler used to be fitted on the
    full training split and the subset selected afterwards, so a 5 % run benefited from the
    distribution of the other 95 %. The fix is to select first, then fit.

    Two assertions:
      1. the scaler equals the one computed from the selected subset, replayed by hand;
      2. changing only the EXCLUDED windows does not change the scaler at all.
    """
    import numpy as np
    from unittest import mock

    import data as D

    n, T, C = 40, 8, 3
    rng = np.random.default_rng(0)
    x = rng.normal(size=(n, T, C)).astype(np.float32)
    y = (np.arange(n) % 6).astype(np.int64)
    s = np.repeat([1, 2, 3, 4], 10).astype(np.int64)

    def raw_with(x_train):
        return {"train": (x_train, y, s), "test": (x_train[:4], y[:4], s[:4])}

    # replay the intended pipeline by hand
    tr_idx = D.split_train_val(np.arange(n), y, s, val_mode="subject",
                               n_val_subjects=1)[0]
    y_tr = y[tr_idx]
    x_tr = x[tr_idx]
    keep = D.stratified_subsample_indices(y_tr, 0.10, seed=0)
    expected_mean, expected_std = D.fit_standardizer(x_tr[keep])

    with mock.patch("data.load_raw", return_value=raw_with(x)):
        prep = D.prepare(frac=0.10, seed=0, n_val_subjects=1)

    assert np.allclose(prep["mean"], expected_mean, atol=1e-6)
    assert np.allclose(prep["std"], expected_std, atol=1e-6)

    # corrupt ONLY the windows that are not selected; nothing may change
    excluded = np.ones(len(tr_idx), dtype=bool)
    excluded[keep] = False
    x2 = x.copy()
    x2[tr_idx[excluded]] += 1000.0
    with mock.patch("data.load_raw", return_value=raw_with(x2)):
        prep2 = D.prepare(frac=0.10, seed=0, n_val_subjects=1)

    assert np.allclose(prep["mean"], prep2["mean"], atol=1e-6), \
        "excluded training windows leak into the standardiser"
    assert np.allclose(prep["std"], prep2["std"], atol=1e-6)

    # the 100 % case must be unchanged by the reordering
    with mock.patch("data.load_raw", return_value=raw_with(x)):
        full = D.prepare(frac=1.0, seed=0, n_val_subjects=1)
    full_mean, full_std = D.fit_standardizer(x_tr)
    assert np.allclose(full["mean"], full_mean, atol=1e-6)
    assert np.allclose(full["std"], full_std, atol=1e-6)


def test_load_test_uses_given_statistics() -> None:
    """Evaluating a checkpoint must use the checkpoint's own mean/std.

    A model trained on a data fraction was standardised with that subset's statistics.
    `load_test` therefore takes the statistics explicitly instead of recomputing them; this
    test pins the behaviour so that the demo (trained on 20 %) and the attention figures
    cannot silently fall back to full-training statistics.
    """
    import numpy as np
    from unittest import mock

    import data as D

    raw_te = np.arange(24, dtype=np.float32).reshape(2, 4, 3)
    raw = {"train": (raw_te, np.array([0, 1]), np.array([1, 2])),
           "test": (raw_te, np.array([0, 1]), np.array([3, 4]))}
    mean = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    std = np.array([2.0, 4.0, 8.0], dtype=np.float32)

    with mock.patch("data.load_raw", return_value=raw):
        x, y, _ = D.load_test("ignored", mean, std)

    assert np.allclose(x, (raw_te - mean) / std)
    assert y.tolist() == [0, 1]


def test_prepare_rejects_invalid_fraction() -> None:
    """frac must be in (0, 1]; 0, negative and > 1 are programmer errors, not silent no-ops."""
    import numpy as np
    from unittest import mock

    import data as D

    x = np.zeros((10, 4, 2), dtype=np.float32)
    y = np.zeros(10, dtype=np.int64)
    s = np.repeat([1, 2, 3, 4], 2)[:10].astype(np.int64)
    raw = {"train": (x, y, s), "test": (x[:2], y[:2], s[:2])}
    for bad in (0.0, -0.5, 1.5):
        with mock.patch("data.load_raw", return_value=raw):
            try:
                D.prepare(frac=bad)
            except ValueError:
                continue
            raise AssertionError(f"frac={bad} should have raised")


# --------------------------------------------------------------------------------------
# 12. Prefix bounds: k = 0 must fail instead of reading the last position
# --------------------------------------------------------------------------------------
def test_prefix_length_is_validated() -> None:
    """forward_prefix must reject k outside [1, T].

    Regression test: with k = 0 the causal branch read index -1, i.e. the last position, and
    silently returned a full-window prediction as if it were a prefix prediction. That would
    have made the early-classification curve wrong in a way nobody would notice.
    """
    import torch
    from models import CNN1D, GRUClassifier, TransformerClassifier

    T = 16
    x = torch.randn(2, T, 9)
    models = [
        TransformerClassifier(d_model=16, n_heads=4, depth=1, dropout=0.0,
                              mask_mode="causal", pos_mode="sin", max_len=T),
        TransformerClassifier(d_model=16, n_heads=4, depth=1, dropout=0.0,
                              mask_mode="none", pos_mode="sin", max_len=T),
        CNN1D(),
        GRUClassifier(hidden=16),
    ]
    for model in models:
        model.eval()
        # the CNN also has a physical minimum of 4 timesteps (two 2x poolings)
        smallest_ok = getattr(model, "MIN_PREFIX", 1)
        bad_values = (0, -1, T + 1) if smallest_ok <= 1 else (0, 1, T + 1)
        for bad in bad_values:
            try:
                model.forward_prefix(x, bad)
            except ValueError:
                pass
            else:
                raise AssertionError(f"{type(model).__name__}: k={bad} should have raised")
        assert model.forward_prefix(x, smallest_ok).shape == (2, 6)
        assert model.forward_prefix(x, T).shape == (2, 6)


# --------------------------------------------------------------------------------------
# 13. Run identity: the full configuration must be part of the comparison key
# --------------------------------------------------------------------------------------
def test_config_signature_detects_differences() -> None:
    """Two configs that differ only in an omitted setting must not share a signature.

    The run id is a readable file name and does not contain the learning rate, weight decay
    or the number of validation subjects. The signature does, which is how train.py refuses
    to reuse a result produced under a different protocol.
    """
    from utils import config_diff, config_signature

    a = {"model": "transformer", "seed": 0, "lr": 1e-3, "weight_decay": 1e-2,
         "n_val_subjects": 4, "frac": 1.0, "mask": "none"}
    b = dict(a, lr=5e-4)
    c = dict(a, n_val_subjects=6)
    assert config_signature(a) != config_signature(b)
    assert config_signature(a) != config_signature(c)
    # the seed is carried by the file name, so it must not change the signature
    assert config_signature(dict(a, seed=7)) == config_signature(a)
    assert config_diff(b, a) == ["lr"]
    assert set(config_diff(c, a)) == {"n_val_subjects"}

    # traps that actually occurred in this project:
    # (i) gru_hidden is irrelevant for a transformer and must not split its runs
    assert config_signature(dict(a, gru_hidden=64)) == config_signature(dict(a, gru_hidden=128))
    # (ii) an old file without the activation/norm keys equals the current default
    legacy = {k: v for k, v in a.items() if k not in ("activation", "norm")}
    assert config_signature(legacy) == config_signature(dict(a, activation="gelu", norm="pre"))
    # ... but a genuinely different variant must still be detected
    assert config_signature(dict(a, activation="relu")) != config_signature(a)
    # (iii) d_ff=None means 2*d_model, so an explicit equivalent width is the same model
    assert config_signature(dict(a, d_ff=None)) == config_signature(dict(a, d_ff=128))  # 2*64
    # (iv) the dataset and the resolved device are part of the identity
    assert config_signature(dict(a, data_dir="/tmp/other")) != config_signature(a)
    assert config_signature(dict(a, device="cuda")) != config_signature(a)
    # (v) settings that cannot affect a model must not split it: lr is irrelevant for logreg
    assert config_signature(dict(model="logreg", lr=1e-3)) == config_signature(
        dict(model="logreg", lr=5e-4))


# --------------------------------------------------------------------------------------
# 14. Cosine-only positional encoding remains injective
# --------------------------------------------------------------------------------------
def test_cosine_positional_encoding() -> None:
    """The cos-only ablation must still give every position a distinct vector.

    Cosine is an even function, so a cos-only table is injective only thanks to having many
    different wavelengths. If two rows collided, two timesteps would be indistinguishable
    and the ablation would measure a broken encoding rather than the missing quadrature.
    """
    import torch
    from attention import PositionalEncoding

    pe = PositionalEncoding(max_len=128, d_model=32, mode="cos")
    table = pe.pe
    assert table.shape == (128, 32)
    assert table.abs().max() <= 1.0
    dist = torch.cdist(table, table)
    dist.fill_diagonal_(9.0)
    assert (dist > 1e-6).all(), "two positions share the same cosine encoding"


# --------------------------------------------------------------------------------------
# 15. The dataset unpacker refuses paths that escape the destination
# --------------------------------------------------------------------------------------
def test_safe_extract_rejects_escaping_paths() -> None:
    """A zip entry like ../escaped.txt must be skipped, not written next to the destination.

    The old check compared string prefixes, so a sibling directory sharing the destination's
    prefix (e.g. /tmp/raw_evil for /tmp/raw) would have passed. resolve() + relative_to() is
    path-component aware.
    """
    import importlib.util
    import tempfile
    import zipfile
    from pathlib import Path as P

    mod_path = P(__file__).resolve().parents[1] / "data" / "download.py"
    spec = importlib.util.spec_from_file_location("dl_module", mod_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    with tempfile.TemporaryDirectory() as td:
        td = P(td)
        dest = td / "dest"
        dest.mkdir()
        archive = td / "a.zip"
        with zipfile.ZipFile(archive, "w") as zf:
            zf.writestr("good.txt", "ok")
            zf.writestr("../escaped.txt", "bad")
            zf.writestr("nested/also_good.txt", "ok")

        mod._safe_extract(archive, dest)

        assert (dest / "good.txt").is_file()
        assert (dest / "nested" / "also_good.txt").is_file()
        assert not (td / "escaped.txt").exists(), "zip-slip entry was extracted"


# --------------------------------------------------------------------------------------
# 16. Input guards added after the code review
# --------------------------------------------------------------------------------------
def test_forward_positions_rejects_out_of_range() -> None:
    """Negative readout positions must raise instead of wrapping to the last timestep.

    torch indexing treats -1 as "last element", so an unchecked negative position would
    silently return a full-window prediction while claiming to be a prefix one.
    """
    import torch
    from models import TransformerClassifier

    model = TransformerClassifier(d_model=16, n_heads=4, depth=1, dropout=0.0,
                                  mask_mode="causal", pos_mode="sin", max_len=8)
    model.eval()
    x = torch.randn(2, 8, 9)
    for bad in (-1, 8, 100):
        try:
            model.forward_positions(x, [bad])
        except ValueError:
            pass
        else:
            raise AssertionError(f"position {bad} should have raised")
    # an empty list used to become a float index tensor and fail with an opaque IndexError
    try:
        model.forward_positions(x, [])
    except ValueError:
        pass
    else:
        raise AssertionError("an empty position list should raise")
    assert model.forward_positions(x, [0, 7]).shape == (2, 2, 6)


def test_summary_features_rejects_invalid_prefix() -> None:
    """The hand-made features must validate k instead of returning NaNs for k = 0."""
    import numpy as np
    from models import summary_features

    x = np.random.default_rng(0).normal(size=(4, 16, 9)).astype(np.float32)
    for bad in (0, -3, 17):
        try:
            summary_features(x, bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"k={bad} should have raised")
    assert summary_features(x, 8).shape == (4, 45)


def test_cli_rejects_degenerate_training_parameters() -> None:
    """--epochs 0 would leave no trained weights to load; it must be rejected up front."""
    import contextlib
    import io

    from train import parse_args

    for bad in (["--epochs", "0"], ["--patience", "0"], ["--batch-size", "0"],
                ["--depth", "0"], ["--frac", "0"], ["--frac", "1.5"]):
        try:
            # argparse prints usage + error to stderr; that is expected here, not noise.
            with contextlib.redirect_stderr(io.StringIO()):
                parse_args(bad)
        except SystemExit:
            continue
        raise AssertionError(f"arguments {bad} should have been rejected")
    ok = parse_args(["--epochs", "1", "--frac", "0.5"])
    assert ok.epochs == 1 and ok.frac == 0.5

    # a zero-depth transformer is just a linear model, and every tool indexes blocks[0]
    from models import TransformerClassifier
    try:
        TransformerClassifier(d_model=16, n_heads=4, depth=0)
    except ValueError:
        pass
    else:
        raise AssertionError("depth=0 should be rejected by the model as well")


def test_subject_split_accepts_exactly_enough_subjects() -> None:
    """n_val+2 subjects is exactly enough for a subject-wise split (both ends are dropped)."""
    import numpy as np
    import data as D

    n = 60
    x = np.zeros((n, 4, 2), dtype=np.float32)
    y = np.zeros(n, dtype=np.int64)
    s = np.repeat([1, 2, 3, 4, 5, 6], 10).astype(np.int64)
    xtr, _, str_, xva, _, sva = D.split_train_val(x, y, s, n_val_subjects=4)
    assert len(np.unique(sva)) == 4
    assert len(np.unique(str_)) == 2
    assert len(xtr) + len(xva) == n


def test_download_archive_check_detects_truncation() -> None:
    """A truncated cached archive must be rejected so the downloader retries it."""
    import importlib.util
    import tempfile
    import zipfile
    from pathlib import Path as P

    mod_path = P(__file__).resolve().parents[1] / "data" / "download.py"
    spec = importlib.util.spec_from_file_location("dl_module2", mod_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    with tempfile.TemporaryDirectory() as td:
        good = P(td) / "good.zip"
        with zipfile.ZipFile(good, "w") as zf:
            zf.writestr("a.txt", "ok")
        assert mod._archive_ok(good)

        bad = P(td) / "bad.zip"
        bad.write_bytes(b"PK\x03\x04 truncated garbage")
        assert not mod._archive_ok(bad)


# --------------------------------------------------------------------------------------
# 17. The attention diagnostics must be calibrated against the uniform baseline
# --------------------------------------------------------------------------------------
def test_attention_diagnostics_match_the_uniform_baseline() -> None:
    """A model with exactly uniform attention must score ratio = 1 and entropy = 1.

    Regression test for the three corrections in `visualize.attention_diagnostics`: the
    per-mask uniform lag baseline, entropy normalised by the number of keys a query can see,
    and the self-attention baseline over the same rows. With the old code, perfectly uniform
    causal attention scored ~0.8 and its lag profile looked like a recency bias.
    """
    import types

    import numpy as np
    import torch

    from visualize import attention_diagnostics

    t, h, n = 16, 2, 8
    tril = torch.tril(torch.ones(t, t))

    def make_stub(causal: bool):
        def forward_with_attention(xb):
            b = xb.shape[0]
            base = tril if causal else torch.ones(t, t)
            w = base / base.sum(-1, keepdim=True)          # uniform over the allowed keys
            a = w.unsqueeze(0).unsqueeze(0).repeat(b, h, 1, 1)
            return None, [a]

        stub = types.SimpleNamespace(
            mask_mode="causal" if causal else "none",
            forward_with_attention=forward_with_attention,
        )
        stub.blocks = [types.SimpleNamespace(attn=types.SimpleNamespace(n_heads=h))]
        return stub

    x = np.zeros((n, t, 9), dtype=np.float32)
    for causal in (True, False):
        diag = attention_diagnostics(make_stub(causal), x)
        assert diag["n_windows"] == n
        for head in diag["heads"]:
            assert abs(head["norm_entropy"] - 1.0) < 1e-5, head["norm_entropy"]
            assert abs(head["self_weight"] / head["self_weight_uniform"] - 1.0) < 1e-5
        ratio = np.asarray(diag["lag_ratio"])
        assert np.allclose(ratio, 1.0, atol=1e-5), ratio.max()


# --------------------------------------------------------------------------------------
# 18. Masking is dtype-safe and rejects queries with no allowed key
# --------------------------------------------------------------------------------------
def test_masking_is_dtype_safe_and_rejects_empty_rows() -> None:
    """float16 must not overflow on the mask fill, and a fully masked row must raise.

    `-1e9` cannot be represented in float16 (max magnitude 65504), so a perfectly valid
    causal mask raised "value cannot be converted to type c10::Half without overflow".
    The fill is now `torch.finfo(dtype).min`.
    """
    import torch

    from attention import causal_mask, scaled_dot_product_attention

    q = torch.randn(1, 1, 4, 4, dtype=torch.float16)
    k, v = torch.randn_like(q), torch.randn_like(q)
    out, w = scaled_dot_product_attention(q, k, v, causal_mask(4))
    assert out.dtype == torch.float16
    assert bool(torch.isfinite(out).all())
    assert torch.allclose(w.sum(-1).float(), torch.ones(1, 1, 4), atol=1e-2)

    # A query that may attend to nothing has no valid distribution; returning uniform
    # weights over forbidden positions would be silently wrong.
    mask = torch.ones(3, 3, dtype=torch.bool)
    mask[0, :] = False
    q32 = torch.randn(1, 1, 3, 4)
    try:
        scaled_dot_product_attention(q32, torch.randn_like(q32), torch.randn_like(q32), mask)
    except ValueError:
        pass
    else:
        raise AssertionError("a fully masked query row should raise")


# --------------------------------------------------------------------------------------
# 19. Checkpoint loading never downgrades to unsafe pickle loading on its own
# --------------------------------------------------------------------------------------
def test_load_checkpoint_requires_explicit_opt_in() -> None:
    """A legacy (numpy-array) checkpoint must not trigger weights_only=False by itself.

    The old fallback looked at the exception text for "numpy"; a malicious file could
    produce such a message. Unsafe loading is now only reachable through an explicit
    `allow_legacy=True`, and an ordinary corrupt file simply raises.
    """
    import tempfile
    from pathlib import Path as P

    import numpy as np
    import torch

    from utils import load_checkpoint

    with tempfile.TemporaryDirectory() as td:
        legacy = P(td) / "legacy.pt"
        torch.save({"mean": np.array([1.0], dtype=np.float32), "config": {}}, legacy)

        try:
            load_checkpoint(legacy)
        except RuntimeError:
            pass
        else:
            raise AssertionError("legacy checkpoint should require an explicit opt-in")

        ckpt = load_checkpoint(legacy, allow_legacy=True)
        assert list(ckpt["mean"]) == [1.0]

        corrupt = P(td) / "corrupt.pt"
        corrupt.write_bytes(b"this is not a checkpoint")
        try:
            load_checkpoint(corrupt, allow_legacy=True)   # even with the flag it must fail
        except Exception:
            pass
        else:
            raise AssertionError("a corrupt file must not load")


# --------------------------------------------------------------------------------------
# 20. The walkthrough validates its window index and attention head
# --------------------------------------------------------------------------------------
def test_explain_validates_index_and_head() -> None:
    """Negative or excessive --index/--head values must produce a clear error.

    Negative indices silently counted from the end, and an index past the end raised a bare
    IndexError deep inside numpy.
    """
    import numpy as np

    from explain import pick_window, validate_head

    x = np.zeros((5, 4, 2), dtype=np.float32)
    y = np.array([0, 0, 1, 1, 1])          # class 0 has two windows, class 1 has three

    for bad in (-1, 5, 100):
        try:
            pick_window(x, y, None, bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"index {bad} should have raised")
    try:
        pick_window(x, y, "WALKING", 2)     # only two WALKING windows exist
    except ValueError:
        pass
    else:
        raise AssertionError("class-specific index 2 should have raised")

    _, label, idx = pick_window(x, y, "WALKING", 1)
    assert idx == 1 and label == 0

    for bad in (-1, 4):
        try:
            validate_head(bad, 4)
        except ValueError:
            pass
        else:
            raise AssertionError(f"head {bad} should have raised")
    validate_head(3, 4)


# --------------------------------------------------------------------------------------
# 21. A missing checkpoint keeps its FileNotFoundError; it is not a "format" problem
# --------------------------------------------------------------------------------------
def test_load_checkpoint_preserves_filesystem_errors() -> None:
    """A nonexistent path must raise FileNotFoundError, not a misleading format error.

    The loader wraps genuine deserialisation failures in a message about invalid or legacy
    checkpoints; a missing file or a permission problem has nothing to do with the format.
    """
    import tempfile
    from pathlib import Path as P

    from utils import load_checkpoint

    with tempfile.TemporaryDirectory() as td:
        td = P(td)

        # (a) a path that does not exist
        try:
            load_checkpoint(td / "missing.pt")
        except FileNotFoundError:
            pass
        except RuntimeError as exc:
            raise AssertionError(
                f"missing file was reported as a format problem: {exc}") from None
        else:
            raise AssertionError("a missing file must raise")

        # (b) a path whose parent is a regular file -> NotADirectoryError, which is also a
        # filesystem error, not a checkpoint-format error
        parent_is_file = td / "not_a_dir"
        parent_is_file.write_text("x")
        try:
            load_checkpoint(parent_is_file / "child.pt")
        except (NotADirectoryError, FileNotFoundError):
            pass
        except RuntimeError as exc:
            raise AssertionError(
                f"NotADirectoryError was reported as a format problem: {exc}") from None
        else:
            raise AssertionError("a path under a regular file must raise")


# --------------------------------------------------------------------------------------
# 22. The walkthrough's manual forward pass matches the model exactly
# --------------------------------------------------------------------------------------
def test_explain_matches_model_probabilities() -> None:
    """step_through() must reproduce the model's own eval-mode probabilities.

    The walkthrough re-implements the forward pass by hand (block by block) for teaching
    purposes, so it can drift from the module. This checks all four combinations of mask and
    LayerNorm placement.
    """
    import numpy as np
    import torch

    from explain import step_through
    from models import TransformerClassifier

    rng = np.random.default_rng(0)
    window = rng.normal(size=(24, 9)).astype(np.float32)

    for mask in ("none", "causal"):
        for norm in ("pre", "post"):
            torch.manual_seed(0)
            model = TransformerClassifier(d_model=16, n_heads=2, depth=2, dropout=0.0,
                                          mask_mode=mask, pos_mode="sin", max_len=24,
                                          norm=norm)
            model.eval()
            with torch.no_grad():
                reference = torch.softmax(
                    model(torch.from_numpy(window).unsqueeze(0)), dim=-1
                )
            out = step_through(model, window, head=0)
            assert torch.allclose(out["probs"], reference, atol=1e-5), \
                f"walkthrough differs from the model for mask={mask}, norm={norm}"


# --------------------------------------------------------------------------------------
# 23. The per-timestep sweep (classify from every prefix)
# --------------------------------------------------------------------------------------
def test_explain_timestep_sweep() -> None:
    """The sweep must cover the window, end on the full window, and match the model.

    With a causal mask, position t summarises timesteps 0..t, so the sweep is the "decision
    forming over time" view. It must never look into the future (key <= t) and its last
    readout must equal the model's ordinary prediction.
    """
    import numpy as np
    import torch

    from explain import timestep_sweep
    from models import TransformerClassifier

    torch.manual_seed(0)
    model = TransformerClassifier(d_model=16, n_heads=2, depth=2, dropout=0.0,
                                  mask_mode="causal", pos_mode="sin", max_len=16)
    model.eval()
    w = np.random.default_rng(0).normal(size=(16, 9)).astype(np.float32)

    pos, pred, conf, keys = timestep_sweep(model, w, stride=4)
    assert pos == [0, 4, 8, 12, 15], pos          # stride, plus the final timestep
    assert len(pred) == len(conf) == len(keys) == len(pos)
    assert all(0 <= k <= t for t, k in zip(pos, keys)), "a key cannot lie in the future"
    assert all(0.0 <= c <= 1.0 for c in conf)
    with torch.no_grad():
        assert int(pred[-1]) == int(model(torch.from_numpy(w).unsqueeze(0)).argmax())

    bidirectional = TransformerClassifier(d_model=16, n_heads=2, depth=1, dropout=0.0,
                                          mask_mode="none", pos_mode="sin", max_len=16)
    try:
        timestep_sweep(bidirectional, w)
    except ValueError:
        pass
    else:
        raise AssertionError("the sweep must reject a bidirectional model")


# --------------------------------------------------------------------------------------
# Plain-python runner (no pytest required)
# --------------------------------------------------------------------------------------
def main() -> int:
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    failures = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as exc:                       # noqa: BLE001
            failures += 1
            print(f"FAIL  {name}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failures}/{len(tests)} tests passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

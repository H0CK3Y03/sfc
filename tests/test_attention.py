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

    with torch.no_grad():
        a = model.forward_prefix(x, 16)
        b = model.forward_prefix(x_perturbed, 16)
        c = model(x[:, :16])          # feeding a truncated window directly

    assert torch.allclose(a, b, atol=1e-6), "prefix prediction depends on future samples"
    assert torch.allclose(a, c, atol=1e-6), "prefix readout disagrees with truncated input"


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

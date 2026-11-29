"""
attention.py -- hand-written multi-head self-attention and a transformer encoder block.

WHY THIS FILE EXISTS
--------------------
The SFC assignment says that for a project which *demonstrates* a mechanism, the important
part of the algorithm must be visible in the student's own source code, and any borrowed
implementation must be cited. We therefore implement scaled dot-product attention and
multi-head attention ourselves, from the formulas, using only basic tensor operations.
`torch.nn.MultiheadAttention` is used ONLY in tests/test_attention.py as a reference
implementation to prove that this file is numerically correct.

Notation used in the comments (shapes are annotated on every line):
    B  = batch size            number of independent windows processed at once
    N  = sequence length       number of timesteps in one window (128 for UCI HAR)
    D  = d_model               width of one token vector (one timestep's representation)
    H  = number of heads       how many independent similarity criteria we compute
    dk = d_k = D / H           width of one head ("key dimension")

THE ONE FORMULA THE WHOLE ARCHITECTURE IS BUILT ON
--------------------------------------------------
    Attention(Q, K, V) = softmax( Q K^T / sqrt(d_k) ) V

Reading it left to right:
    Q (B,H,N,dk)   "queries"  -- what each position is looking for
    K (B,H,N,dk)   "keys"     -- what each position offers to be matched against
    V (B,H,N,dk)   "values"   -- actual content that gets handed over
    Q K^T          (B,H,N,N)  -- dot product between every pair of positions = similarity
    / sqrt(dk)                -- keeps the softmax out of its saturated (flat-gradient) region
    softmax(dim=-1)           -- each row becomes a probability distribution over positions
    ... V                     -- each output is a weighted average of value vectors

There is no loop over timesteps anywhere: the whole sequence is processed by matrix
multiplications, which is what makes a transformer fast on parallel hardware.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


# --------------------------------------------------------------------------------------
# Masks
# --------------------------------------------------------------------------------------
def causal_mask(n: int, device: torch.device | None = None) -> torch.Tensor:
    """Build an (N, N) boolean mask where entry [i, j] is True iff position i MAY look at j.

    A causal (a.k.a. autoregressive) mask forbids looking into the future:
    position 0 sees only 0, position 1 sees 0..1, ..., position N-1 sees everything.

        [[T, F, F, F],
         [T, T, F, F],
         [T, T, T, F],
         [T, T, T, T]]

    `torch.tril` = "triangular lower": keeps the lower triangle (including the diagonal)
    and zeroes everything above it.

    Why we need it in this project: with this mask the output at position t is a function
    of timesteps 0..t only. That single property gives us "early classification" for free --
    we can classify from the first 64 samples of a window by reading the output at
    position 63, and the answer is guaranteed not to depend on samples 64..127.
    """
    return torch.tril(torch.ones(n, n, dtype=torch.bool, device=device))


def build_mask(n: int, mode: str, device: torch.device | None = None) -> torch.Tensor | None:
    """Map a CLI string to a mask tensor (or None = no masking = bidirectional attention).

    mode = "none"   -> every position sees every position (standard encoder, e.g. BERT)
    mode = "causal" -> only the past (used for the early-classification experiment)
    """
    if mode == "none":
        return None
    if mode == "causal":
        return causal_mask(n, device)
    raise ValueError(f"unknown mask mode: {mode!r} (expected 'none' or 'causal')")


# --------------------------------------------------------------------------------------
# Positional encoding
# --------------------------------------------------------------------------------------
class PositionalEncoding(nn.Module):
    """Add position information to token vectors.

    WHY: self-attention is permutation-equivariant -- it only knows *which* vectors are in
    the sequence, not *in what order*. If you shuffle the timesteps, every output is
    shuffled the same way and the model cannot tell the difference. Time-series data is
    meaningless without order, so we must inject the position explicitly.

    Four modes, selectable from the command line so the effect can be ablated:

    "sin" (sinusoidal, Vaswani et al. 2017, no parameters):
        PE(pos, 2i)   = sin(pos / 10000^(2i/D))
        PE(pos, 2i+1) = cos(pos / 10000^(2i/D))
      Each dimension pair is a sinusoid with a different wavelength, from 2*pi (fast, low
      dimensions) to 10000*2*pi (slow, high dimensions). Every position therefore gets a
      unique "fingerprint", like the hands of a clock: the fast hands identify the exact
      position, the slow hands identify the rough region. A useful side effect is that
      PE(pos + k) is a fixed rotation of PE(pos), so a linear layer can learn
      "look k steps back" independently of the absolute position.

    "learned" (nn.Embedding):
        one trainable vector per position, learned by gradient descent. Slightly more
        flexible, but it adds N*D parameters and cannot extrapolate to longer windows.

    "cos":  cosine-only table (ablation): same frequency range, no sin/cos quadrature.

    "none": no position information at all. Used as an ablation: if accuracy survives,
           the model is exploiting something other than temporal order (a red flag).
    """

    def __init__(self, max_len: int, d_model: int, mode: str = "sin") -> None:
        super().__init__()
        self.mode = mode
        self.max_len = max_len

        if mode == "sin":
            # Precompute the (max_len, D) table once; it never changes during training.
            pe = torch.zeros(max_len, d_model)                      # (N, D)
            position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)  # (N, 1)
            # 10000^(-2k/D) written as exp(-2k/D * ln(10000)) for numerical stability,
            # where k indexes the sin/cos PAIR (k = 0, 1, 2, ...). There are ceil(D/2)
            # pairs, so arange(0, D, 2) gives ceil(D/2) exponents.
            div_term = torch.exp(
                torch.arange(0, d_model, 2, dtype=torch.float32)
                * (-math.log(10000.0) / d_model)
            )                                                        # (ceil(D/2),)
            pe[:, 0::2] = torch.sin(position * div_term)             # ceil(D/2) columns
            # For EVEN D the two slices have equal width and this is exactly the standard
            # encoding (bit-identical to the original construction). For ODD D there is one
            # more even column than odd columns, so the cos slice takes the first floor(D/2)
            # exponents -- previously that mismatch raised a tensor-size error.
            pe[:, 1::2] = torch.cos(position * div_term[: d_model // 2])
            # register_buffer = "part of the module's state, saved with the model, moved to
            # the GPU with .to(device), but NOT optimised by gradient descent".
            self.register_buffer("pe", pe, persistent=False)

        elif mode == "cos":
            # A cosine-only variant, used as an ablation: every dimension is a cosine, so
            # there is no sin/cos quadrature (no phase information). Note that it ALSO uses a
            # denser frequency grid than the sinusoidal encoding (one frequency per dimension
            # instead of one per sin/cos pair), so it is not an isolated test of the pairing
            # alone -- say so in the report. With the standard encoding, the pair
            # (sin, cos) at one frequency encodes both the value and the direction of a
            # rotation, which is what makes "look k steps back" a simple linear map. The
            # cosine-only table loses that property and is only injective by having many
            # different wavelengths -- test_positional_encoding checks that it still is.
            position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)  # (N,1)
            dims = torch.arange(0, d_model, dtype=torch.float32)                   # (D,)
            div = torch.exp(-math.log(10000.0) * dims / d_model)                   # (D,)
            pe = torch.cos(position * div)                                        # (N,D)
            self.register_buffer("pe", pe, persistent=False)

        elif mode == "learned":
            self.embed = nn.Embedding(max_len, d_model)

        elif mode == "none":
            pass
        else:
            raise ValueError(f"unknown positional encoding: {mode!r}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, N, D) token vectors -> (B, N, D) with position information added."""
        n = x.size(1)
        if n > self.max_len:
            raise ValueError(f"sequence of length {n} exceeds max_len {self.max_len}")

        # "sin" and "cos" both carry a precomputed table in the buffer `pe`; they differ
        # only in how the table was built. (Missing the "cos" case here made the cosine
        # ablation silently identical to no positional encoding at all -- caught by
        # test_positional_encoding_modes_are_applied.)
        if self.mode in ("sin", "cos"):
            return x + self.pe[:n]                                   # broadcast over B
        if self.mode == "learned":
            positions = torch.arange(n, device=x.device)
            return x + self.embed(positions).unsqueeze(0)            # (1,N,D) + (B,N,D)
        return x                                                     # mode == "none"


# --------------------------------------------------------------------------------------
# Scaled dot-product attention, single head
# --------------------------------------------------------------------------------------
def scaled_dot_product_attention(
    q: torch.Tensor,        # (B, H, N, dk) queries
    k: torch.Tensor,        # (B, H, N, dk) keys
    v: torch.Tensor,        # (B, H, N, dk) values
    mask: torch.Tensor | None = None,   # (N, N) or (B,1,N,N) bool, True = "may attend"
    dropout: nn.Module | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The core operation, written out step by step.

    Returns (output, attention_weights):
        output            (B, H, N, dk)  -- weighted sums of values
        attention_weights (B, H, N, N)   -- the softmax matrix, kept for visualisation.

    Note on the returned weights: during TRAINING the dropout module is applied to them
    before they are returned, so rows no longer sum to one and a few weights are zeroed at
    random. In eval mode (dropout off) they are the exact softmax matrix. Call `.eval()`
    before reading them for any analysis or figure.
    """
    dk = q.size(-1)

    # STEP 1: similarity between every query and every key. `.transpose(-2, -1)` swaps the
    # last two axes, so (B,H,dk,N)^T gives (B,H,N,N): entry [i,j] = q_i . k_j.
    # A dot product is large and positive when two vectors point in the same direction.
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(dk)    # (B, H, N, N)

    # STEP 2: mask. Where the mask is False we write the smallest FINITE value of the score
    # dtype, so that after exp() the weight becomes exactly 0 -- "you may not see this
    # position". The fill must be dtype-safe: -1e9 cannot be represented in float16 and
    # raises "value cannot be converted to type c10::Half without overflow".
    #
    # A query with no allowed key has no valid attention distribution. Masking its whole row
    # would make every entry equal, and softmax would happily return a uniform distribution
    # over positions that were explicitly forbidden -- a plausible-looking wrong answer.
    # We reject it instead.
    if mask is not None:
        if not bool(mask.any(dim=-1).all()):
            raise ValueError(
                "attention mask leaves at least one query with no allowed key; "
                "every row must allow at least one position"
            )
        # `masked_fill` is elementwise; the mask (N,N) broadcasts over (B,H,N,N).
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)

    # STEP 3: softmax over the last axis = "over which source positions do I distribute
    # my attention". Each row sums to 1, so the output is a convex combination of values.
    weights = torch.softmax(scores, dim=-1)                          # (B, H, N, N)

    # Dropout on the attention weights is one of the regularisers used in the original
    # transformer. Setting 0.0 during evaluation and small values during training.
    if dropout is not None:
        weights = dropout(weights)

    # STEP 4: apply the weights to the values. (B,H,N,N) @ (B,H,N,dk) -> (B,H,N,dk).
    # Row i of the output = sum_j weights[i,j] * v_j.
    out = torch.matmul(weights, v)                                   # (B, H, N, dk)
    return out, weights


# --------------------------------------------------------------------------------------
# Multi-head attention
# --------------------------------------------------------------------------------------
class MultiHeadSelfAttention(nn.Module):
    """H independent attention heads over the same sequence, computed in parallel.

    THE IDEA: one attention head can only express ONE similarity criterion. We therefore
    run H of them side by side, each with its own learned projections, and concatenate
    the results. Head 1 might learn "look at the previous timestep", head 2 "look at the
    same phase of the daily cycle", etc. This is learned, not programmed.

    SHAPES: the input (B,N,D) is projected to (B,N,D) three times (queries, keys, values)
    and then split into H chunks of size dk = D/H, giving (B,H,N,dk) after transposing.
    Work per head is D/H wide, so H heads cost the same as one head of width D.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        # Learnable projections. bias=False is the usual choice inside transformers
        # (the following LayerNorm makes biases redundant).
        # Each is (D -> D); after reshaping it becomes H separate (D -> dk) maps.
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)

        # W_O mixes the concatenated heads back into one D-dimensional vector per position.
        self.out_proj = nn.Linear(d_model, d_model)

        self.attn_dropout = nn.Dropout(dropout)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """(B, N, D) -> (B, H, N, dk): cut the D features into H groups of dk."""
        b, n, _ = x.shape
        # view = reinterpret the flat D features as (H, dk). Then transpose so that the
        # head axis comes before the position axis. No data is copied or lost.
        return x.view(b, n, self.n_heads, self.d_k).transpose(1, 2)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """x: (B,N,D) -> output (B,N,D), attention weights (B,H,N,N)."""
        b, n, _ = x.shape

        q = self._split_heads(self.w_q(x))       # (B, H, N, dk)
        k = self._split_heads(self.w_k(x))       # (B, H, N, dk)
        v = self._split_heads(self.w_v(x))       # (B, H, N, dk)

        out, weights = scaled_dot_product_attention(
            q, k, v, mask=mask, dropout=self.attn_dropout
        )                                        # out (B,H,N,dk), weights (B,H,N,N)

        # Re-assemble: transpose back to (B,N,H,dk) and flatten the last two axes so the
        # heads are concatenated side by side -> (B, N, D).
        out = out.transpose(1, 2).contiguous().view(b, n, self.d_model)

        # Final linear mixing across heads.
        return self.out_proj(out), weights


# --------------------------------------------------------------------------------------
# One transformer encoder block
# --------------------------------------------------------------------------------------
class EncoderBlock(nn.Module):
    """One transformer encoder block, with the two variants the SFC lecture mentions.

    The block always has the same four ingredients (lecture "Transformerový blok"):
    multi-head self-attention, a position-wise feed-forward network, residual connections
    (the "reziduální stream") and LayerNorm. What changes between variants is the ORDER of
    normalisation and the activation inside the FFN.

    norm="pre"  (modern default, used by our main model):
        x = x + Dropout(Attention(LayerNorm(x)))      <- mixes information BETWEEN timesteps
        x = x + Dropout(FFN(LayerNorm(x)))            <- transforms each timestep separately
      The residual path is a clean identity, so gradients flow without any scaling. A final
      LayerNorm is needed once, after the last block.

    norm="post"  (the original 2017 paper; the lecture notes this as the variant
                  "LN po Attention"):
        x = LayerNorm(x + Dropout(Attention(x)))
        x = LayerNorm(x + Dropout(FFN(x)))
      No final LayerNorm is needed. Post-LN is more sensitive to the learning rate and
      usually wants warm-up, but it is what the original architecture used, so we test it.

    activation="relu"  -> max(0, x)      (what the lecture shows: "FFN 2 vrstvy s ReLU")
    activation="gelu"  -> smooth ReLU    (what BERT/GPT use in practice)

    Two ideas worth remembering for the defence:

    * RESIDUAL CONNECTION ("x + ..."): the block only has to learn the *change* it wants
      to make, and the gradient always has a direct identity route through the "+": the
      block's derivative is 1 + f'(x). That sum can still be small, but the gradient does not
      have to pass through f' at all, which is what makes stacking many blocks trainable.

    * ATTENTION vs FFN: attention is the only place where information moves between
      timesteps. The FFN is applied to each timestep independently (same weights for all
      positions), so it cannot mix time -- it only transforms features.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        activation: str = "gelu",
        norm: str = "pre",
    ) -> None:
        super().__init__()
        if norm not in ("pre", "post"):
            raise ValueError(f"unknown norm placement: {norm!r}")
        if activation not in ("relu", "gelu"):
            raise ValueError(f"unknown activation: {activation!r}")
        self.norm = norm

        # LayerNorm is created for both variants; only *where* it is applied differs.
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)

        self.attn = MultiHeadSelfAttention(d_model, n_heads, dropout=dropout)
        self.drop1 = nn.Dropout(dropout)

        # The position-wise MLP ("FFN" = feed-forward network). d_ff is typically 2x-4x
        # d_model. Two linear layers with one nonlinearity in between, as in the lecture.
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU() if activation == "gelu" else nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.drop2 = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.norm == "pre":
            # normalise the input of each sub-layer, then add the result to an untouched x
            attn_out, weights = self.attn(self.ln1(x), mask=mask)
            x = x + self.drop1(attn_out)                 # residual connection #1
            x = x + self.drop2(self.ffn(self.ln2(x)))    # residual connection #2
            return x, weights

        # post-LN: normalise AFTER the residual addition
        attn_out, weights = self.attn(x, mask=mask)
        x = self.ln1(x + self.drop1(attn_out))
        x = self.ln2(x + self.drop2(self.ffn(x)))
        return x, weights


# --------------------------------------------------------------------------------------
# Utilities for the report
# --------------------------------------------------------------------------------------
def describe_shapes(b: int = 32, n: int = 128, d_model: int = 64, n_heads: int = 4,
                    d_ff: int | None = None) -> str:
    """Print the tensor shapes flowing through one block -- useful when writing the report.

    Run:  python src/attention.py
    """
    dk = d_model // n_heads
    d_ff = d_ff if d_ff is not None else 2 * d_model
    lines = [
        "Shapes for one encoder block",
        "----------------------------",
        f"input x                ({b}, {n}, {d_model})",
        f"Q, K, V per head       ({b}, {n_heads}, {n}, {dk})",
        f"similarity Q K^T       ({b}, {n_heads}, {n}, {n})   <- the O(n^2) tensor: "
        f"{b * n_heads * n * n * 4 / 1e6:.1f} MB in float32",
        f"attention weights      ({b}, {n_heads}, {n}, {n})",
        f"head output            ({b}, {n_heads}, {n}, {dk})",
        f"after concat + W_O     ({b}, {n}, {d_model})",
        f"FFN intermediate       ({b}, {n}, {d_ff})",
        "----------------------------",
        "Note: doubling n (128 -> 256) quadruples the attention tensors, not doubles them.",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    print(describe_shapes())

    # Tiny self-check you can read and run without installing anything else.
    torch.manual_seed(0)
    x = torch.randn(2, 5, 8)
    mha = MultiHeadSelfAttention(d_model=8, n_heads=2)
    out, w = mha(x)
    print("output shape:", tuple(out.shape), "| attention shape:", tuple(w.shape))
    print("each attention row sums to 1:", torch.allclose(w.sum(-1), torch.ones(2, 2, 5)))

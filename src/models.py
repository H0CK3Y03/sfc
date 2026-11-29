"""
models.py -- the four models that are compared in the experiment, plus two trivial
baselines.

The whole point of the project is a *fair* comparison, so every model:

  * receives exactly the same input        (B, T, 9) standardised windows
  * is trained on exactly the same windows (same split, same seeds, same subsample)
  * is evaluated with the same metrics     (accuracy, macro-F1)
  * reports its parameter count and training time

The three neural models share one interface:

    forward(x)               -> logits (B, 6)              normal prediction
    forward_prefix(x, k)     -> logits (B, 6)              prediction from the FIRST k samples
    count_params()           -> int                        trainable parameters

The two classical baselines are not torch modules and expose
`predict(x, k=None) -> labels` and `count_params()` instead; `train.py` branches on the model
name for those. Either way, the k-prefix path is what makes the early-classification
experiment possible: instead of using all 128 timesteps, ask the model after 16, 32, 48 ...
samples.

Model families:
    Transformer  -- attention over timesteps            (the subject of the project)
    CNN1D        -- local convolutional features         (the strong baseline)
    GRU          -- recurrent sequence model             (the sequential baseline)
    LogReg       -- classical model on hand-made features (the simple reference)
    Majority     -- always predicts the most common class (the sanity floor)
"""

from __future__ import annotations


import numpy as np
import torch
import torch.nn as nn

from attention import EncoderBlock, PositionalEncoding, build_mask

N_CHANNELS = 9
N_CLASSES = 6


# --------------------------------------------------------------------------------------
# 1. Transformer encoder classifier  (the model under study)
# --------------------------------------------------------------------------------------
class TransformerClassifier(nn.Module):
    """A transformer ENCODER followed by a classification head.

    Pipeline (T = number of timesteps used, C = 9 channels):

        x (B, T, C)
          -> Linear(C -> D)            every timestep becomes a D-dimensional "token"
          -> + positional encoding     so the model knows the order of timesteps
          -> depth x EncoderBlock      attention (mixes timesteps) + FFN (per timestep)
          -> final LayerNorm
          -> readout:
                mask="none"    mean over all T timestep vectors  (bidirectional encoder)
                mask="causal"  the vector at the LAST position     (it has seen 0..T-1)
          -> Linear(D -> 6)            class logits

    Why two readouts: with a causal mask, position t's vector is a function of timesteps
    0..t only. Averaging all positions would mix in vectors that saw the future, which
    would break the "early classification" guarantee. Reading the last position keeps it
    exact: everything the classifier knows comes from timesteps <= t.
    """

    def __init__(
        self,
        d_model: int = 64,
        n_heads: int = 4,
        depth: int = 2,
        d_ff: int | None = None,
        dropout: float = 0.1,
        mask_mode: str = "none",
        pos_mode: str = "sin",
        max_len: int = 128,
        n_channels: int = N_CHANNELS,
        n_classes: int = N_CLASSES,
        activation: str = "gelu",
        norm: str = "pre",
    ) -> None:
        super().__init__()
        if depth < 1:
            # A transformer with no block is just a linear model on one timestep, and every
            # downstream tool (attention maps, the walkthrough) indexes blocks[0].
            raise ValueError(f"depth must be >= 1, got {depth}")
        self.mask_mode = mask_mode
        self.max_len = max_len
        self.norm = norm
        d_ff = d_ff if d_ff is not None else 2 * d_model

        # "Patch/token embedding": a per-timestep linear projection. One timestep of nine
        # sensor readings (9 numbers) becomes a 64-number vector. Learned from scratch.
        self.input_proj = nn.Linear(n_channels, d_model)
        self.pos_enc = PositionalEncoding(max_len, d_model, mode=pos_mode)
        self.drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList(
            [EncoderBlock(d_model, n_heads, d_ff, dropout,
                          activation=activation, norm=norm)
             for _ in range(depth)]
        )
        # With pre-LN the residual stream is never normalised inside the blocks, so one
        # final LayerNorm is needed before pooling. With post-LN every block already ends
        # with a LayerNorm, so adding another would be redundant (and would change the
        # parameter count of the two variants for no reason).
        self.ln_final = nn.LayerNorm(d_model) if norm == "pre" else nn.Identity()
        self.head = nn.Linear(d_model, n_classes)

    # -- internals -----------------------------------------------------------------
    def _encode(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Run the encoder stack. Returns (B, T, D) hidden states and the attention maps."""
        n = x.size(1)
        h = self.input_proj(x)               # (B, T, D)
        h = self.pos_enc(h)                  # (B, T, D)
        h = self.drop(h)

        mask = build_mask(n, self.mask_mode, x.device)   # None or (T, T) bool
        attn_maps = []
        for block in self.blocks:
            h, w = block(h, mask)
            attn_maps.append(w)              # each (B, H, T, T), kept for the report
        return self.ln_final(h), attn_maps

    # -- public API ----------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Standard prediction: logits (B, 6)."""
        h, _ = self._encode(x)
        if self.mask_mode == "causal":
            pooled = h[:, -1]                # last position = has seen the whole window
        else:
            pooled = h.mean(dim=1)           # average pooling over timesteps
        return self.head(pooled)

    def forward_positions(self, x: torch.Tensor, positions: list[int]) -> torch.Tensor:
        """Logits at several readout positions at once -> (B, len(positions), 6).

        Used by the "anytime" training loss: with a causal mask, the vector at position t
        is a valid summary of timesteps 0..t, so we can train the classifier to be correct
        at 16, 32, 48 ... samples simultaneously. One model, many speeds.
        """
        if self.mask_mode != "causal":
            raise RuntimeError("forward_positions is only meaningful with mask_mode='causal'")
        if len(positions) == 0:
            # An empty list becomes a FLOAT tensor in torch.as_tensor, which then fails with
            # "tensors used as indices must be long, int, byte or bool" -- an opaque error
            # for what is simply a caller mistake.
            raise ValueError("positions must contain at least one readout position")
        n = x.size(1)
        # Validate like forward_prefix does: a negative index would wrap around in torch
        # and silently read the last position instead of raising.
        for p in positions:
            if not isinstance(p, int) or isinstance(p, bool) or not (0 <= p < n):
                raise ValueError(f"readout position must be in [0, {n - 1}], got {p!r}")
        h, _ = self._encode(x)
        idx = torch.as_tensor(positions, dtype=torch.long, device=h.device)
        return self.head(h[:, idx])          # (B, K, 6)

    def forward_prefix(self, x: torch.Tensor, k: int) -> torch.Tensor:
        """Predict using only the first k timesteps. Logits (B, 6).

        k must be in [1, T]. The lower bound is enforced rather than assumed: with k = 0 the
        causal branch would read position -1, i.e. the last position, and quietly return a
        full-window prediction labelled as a "prefix" one.
        """
        if not isinstance(k, int) or isinstance(k, bool):
            raise TypeError(f"prefix length k must be an int, got {type(k).__name__}")
        if not (1 <= k <= x.size(1)):
            # k = 0 would slice an empty tensor; fail loudly rather than deep inside the GRU.
            raise ValueError(
                f"prefix length k must be in [1, {x.size(1)}], got {k}"
            )
        # Truncate in BOTH cases. For a causal model, reading the last position of x[:, :k] is
        # exactly the value of position k-1 of the full window -- that is what the mask
        # guarantees -- but it computes k timesteps instead of T. Measured on the shipped
        # checkpoint, the two paths are bit-identical for k = 16..128, so this is a pure
        # compute saving. (The full-window readout is still available via forward_positions,
        # which the anytime loss needs.)
        return self.forward(x[:, :k])

    def forward_with_attention(self, x: torch.Tensor):
        """Same as forward(), but also return the per-layer attention maps (for figures)."""
        h, attn_maps = self._encode(x)
        pooled = h[:, -1] if self.mask_mode == "causal" else h.mean(dim=1)
        return self.head(pooled), attn_maps

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# --------------------------------------------------------------------------------------
# 2. 1D convolutional baseline
# --------------------------------------------------------------------------------------
class CNN1D(nn.Module):
    """Small temporal CNN: three convolution layers, then global average pooling.

    KEY IDEAS (worth being able to explain):
      * A 1D convolution slides a learned kernel (here width 5 = 0.1 s) along time and
        computes a dot product with each local patch. It is a *local pattern detector*.
      * The SAME kernel is used at every position (weight sharing), so the model has very
        few parameters and is translation-invariant: a spike is detected wherever it is.
      * Stacking layers grows the receptive field: 5 -> 5+4 ... so deeper layers see
        longer motifs, even though no single layer sees the whole window.
      * Batch normalisation (BN) re-centres activations per mini-batch; it makes
        training more stable and slightly regularises.
      * AdaptiveAvgPool1d(1) averages each feature map over time, so the head is
        independent of the window length -- which is what lets it accept shorter prefixes.

    Note the permute: PyTorch convolutions expect (B, channels, timesteps), while our data
    is (B, timesteps, channels).
    """

    def __init__(self, dropout: float = 0.1, n_classes: int = N_CLASSES) -> None:
        super().__init__()
        # Widths are chosen so that the parameter count is in the same range as the
        # transformer (≈ 55 k vs ≈ 68 k), because a comparison against a much smaller
        # baseline is not a fair test of the *architecture*.
        self.features = nn.Sequential(
            nn.Conv1d(N_CHANNELS, 48, kernel_size=5, padding=2),   # "same" padding
            nn.BatchNorm1d(48),
            nn.ReLU(),
            nn.MaxPool1d(2),                                      # T -> T/2
            nn.Conv1d(48, 96, kernel_size=5, padding=2),
            nn.BatchNorm1d(96),
            nn.ReLU(),
            nn.MaxPool1d(2),                                      # T -> T/4
            nn.Conv1d(96, 96, kernel_size=3, padding=1),
            nn.BatchNorm1d(96),
            nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)     # (B, 96, T') -> (B, 96, 1)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(96, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.transpose(1, 2)                   # (B, T, 9) -> (B, 9, T)
        h = self.features(h)                    # (B, 96, T/4)
        h = self.pool(h).squeeze(-1)            # (B, 96)
        return self.head(self.drop(h))

    # Two MaxPool1d(2) layers halve the length twice, so fewer than 4 timesteps would leave
    # an empty tensor and fail deep inside torch with a cryptic max_pool1d error.
    MIN_PREFIX = 4

    def forward_prefix(self, x: torch.Tensor, k: int) -> torch.Tensor:
        # A CNN simply gets a shorter input; nothing else changes. Note that the model was
        # trained on 128-sample windows, so short prefixes are a mild distribution shift.
        if not isinstance(k, int) or isinstance(k, bool):
            raise TypeError(f"prefix length k must be an int, got {type(k).__name__}")
        if not (self.MIN_PREFIX <= k <= x.size(1)):
            raise ValueError(
                f"CNN prefix length k must be in [{self.MIN_PREFIX}, {x.size(1)}] "
                f"(two 2x poolings need at least {self.MIN_PREFIX} timesteps), got {k}"
            )
        return self.forward(x[:, :k])

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# --------------------------------------------------------------------------------------
# 3. GRU baseline
# --------------------------------------------------------------------------------------
class GRUClassifier(nn.Module):
    """One-layer gated recurrent unit reading the window timestep by timestep.

    A GRU keeps a hidden state h_t (128 numbers here) and updates it at every timestep:

        z_t = sigmoid(...)                  update gate: blend old and new memory
        r_t = sigmoid(...)                  reset gate : how much past to consult
        h~  = tanh(...)                     candidate memory
        h_t = (1 - z_t) * h_{t-1} + z_t * h~

    The additive update (instead of repeated matrix multiplication) is what lets the
    gradient survive over long sequences -- the problem vanilla RNNs have.

    The last hidden state summarises the whole window and is fed to a linear classifier.
    Unlike attention, information must travel through every intermediate timestep, so the
    "path length" from sample 1 to the output is 128 steps instead of 1.
    """

    def __init__(
        self, hidden: int = 128, dropout: float = 0.1, n_classes: int = N_CLASSES
    ) -> None:
        super().__init__()
        self.gru = nn.GRU(input_size=N_CHANNELS, hidden_size=hidden, num_layers=1,
                          batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, h_n = self.gru(x)                    # h_n (1,B,H) is all we need
        return self.head(self.drop(h_n[-1]))    # last hidden state -> logits

    def forward_prefix(self, x: torch.Tensor, k: int) -> torch.Tensor:
        if not isinstance(k, int) or isinstance(k, bool):
            raise TypeError(f"prefix length k must be an int, got {type(k).__name__}")
        if not (1 <= k <= x.size(1)):
            # k = 0 would slice an empty tensor; fail loudly rather than deep inside the GRU.
            raise ValueError(
                f"prefix length k must be in [1, {x.size(1)}], got {k}"
            )
        return self.forward(x[:, :k])

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# --------------------------------------------------------------------------------------
# 4. Classical reference: logistic regression on summary statistics
# --------------------------------------------------------------------------------------
def summary_features(x: np.ndarray, k: int | None = None) -> np.ndarray:
    """Turn each window into 45 hand-made numbers (9 channels x 5 statistics).

    Why bother: this is the "no deep learning" reference. If a transformer cannot beat
    mean/std/min/max/RMS per channel, the extra machinery is not buying anything.

    Statistics per channel:
        mean    average level
        std     variability (walking is much more variable than sitting)
        min     extreme low
        max     extreme high
        rms     root mean square = sqrt(mean(x^2)), i.e. signal energy

    x: (N, T, C) numpy, k: use only the first k timesteps (for early classification).
    """
    if k is not None:
        if not isinstance(k, int) or isinstance(k, bool) or not (1 <= k <= x.shape[1]):
            raise ValueError(f"prefix length k must be in [1, {x.shape[1]}], got {k!r}")
        x = x[:, :k, :]
    feats = np.stack(
        [
            x.mean(axis=1),
            x.std(axis=1),
            x.min(axis=1),
            x.max(axis=1),
            np.sqrt((x ** 2).mean(axis=1)),
        ],
        axis=-1,
    )                                            # (N, C, 5)
    return feats.reshape(len(x), -1)             # (N, 45)


class SummaryLogReg:
    """scikit-learn logistic regression with feature standardisation.

    Implemented with sklearn rather than by hand on purpose: this baseline is not the
    contribution of the project, and using a well-tested implementation removes doubt.
    (The assignment allows libraries; what must be ours is the attention mechanism.)
    """

    name = "logreg"

    def __init__(self, seed: int = 0) -> None:
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        # max_iter is raised because lbfgs sometimes needs more iterations to converge.
        self.model = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, random_state=seed),
        )

    def fit(self, x: np.ndarray, y: np.ndarray) -> "SummaryLogReg":
        self.model.fit(summary_features(x), y)
        return self

    def predict(self, x: np.ndarray, k: int | None = None) -> np.ndarray:
        return self.model.predict(summary_features(x, k))

    def count_params(self) -> int:
        # 45 coefficients per class + 6 intercepts. Reported for the comparison table.
        lr = self.model[-1]
        return int(lr.coef_.size + lr.intercept_.size)


# --------------------------------------------------------------------------------------
# 5. Sanity floor: always predict the most frequent class
# --------------------------------------------------------------------------------------
class MajorityBaseline:
    """Predicts the most common training class for every window.

    This exists to protect you. UCI HAR is fairly balanced (about 17 % per class), so any
    real model must reach ~85-95 %. If your fancy model scores 20 %, the bug is in the
    pipeline, not in the model.
    """

    name = "majority"

    def fit(self, x: np.ndarray, y: np.ndarray) -> "MajorityBaseline":
        self.cls = int(np.bincount(y, minlength=N_CLASSES).argmax())
        return self

    def predict(self, x: np.ndarray, k: int | None = None) -> np.ndarray:
        return np.full(len(x), self.cls, dtype=np.int64)

    def count_params(self) -> int:
        return 1


# --------------------------------------------------------------------------------------
# Factory
# --------------------------------------------------------------------------------------
def build_model(name: str, cfg: dict) -> nn.Module | SummaryLogReg | MajorityBaseline:
    """Create a model from the CLI configuration dict.

    Keeping construction in one place guarantees that every model is built from the same
    config, which matters when results are compared across models.
    """
    if name == "transformer":
        return TransformerClassifier(
            d_model=cfg["d_model"],
            n_heads=cfg["n_heads"],
            depth=cfg["depth"],
            d_ff=cfg.get("d_ff"),
            dropout=cfg["dropout"],
            mask_mode=cfg["mask"],
            pos_mode=cfg["pos_encoding"],
            max_len=cfg.get("max_len", 128),
            activation=cfg.get("activation", "gelu"),
            norm=cfg.get("norm", "pre"),
        )
    if name == "cnn":
        return CNN1D(dropout=cfg["dropout"])
    if name == "gru":
        return GRUClassifier(hidden=cfg.get("gru_hidden", 128), dropout=cfg["dropout"])
    if name == "logreg":
        return SummaryLogReg(seed=cfg["seed"])
    if name == "majority":
        return MajorityBaseline()
    raise ValueError(f"unknown model: {name!r}")


def count_params(model) -> int:
    """Uniform parameter count for the comparison table."""
    if hasattr(model, "count_params"):
        return model.count_params()
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def readout_positions(n: int, every: int = 16, min_k: int = 16) -> list[int]:
    """The readout positions used by the anytime objective and the early-classification
    sweep. For n=128 and every=16: [15, 31, 47, 63, 79, 95, 111, 127], i.e. "after 16,
    32, ... 128 samples". Positions are 0-based, so prefix length k = position + 1."""
    return [k - 1 for k in range(min_k, n + 1, every)]


if __name__ == "__main__":
    # Print parameter counts so the comparison table can be checked by hand:
    #   python src/models.py
    torch.manual_seed(0)
    cfg = dict(d_model=64, n_heads=4, depth=2, d_ff=None, dropout=0.1,
               mask="none", pos_encoding="sin", seed=0)
    x = torch.randn(4, 128, 9)
    for name in ("transformer", "cnn", "gru"):
        m = build_model(name, cfg)
        with torch.no_grad():
            out = m(x)
        print(f"{name:<12} params={count_params(m):7d}  output={tuple(out.shape)}  "
              f"prefix32={tuple(m.forward_prefix(x, 32).shape)}")

    cm = build_model("transformer", {**cfg, "mask": "causal"})
    with torch.no_grad():
        print("causal       positions:", tuple(cm.forward_positions(x, [15, 31]).shape),
              " prefix32:", tuple(cm.forward_prefix(x, 32).shape))

"""T1DMAI — encoder-only transformer for risk-space BG forecasting, fp32-native.

A masked patch withholds feat 0 (CGM, risk space); the trailing bg_masked feat announces it.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import config  # noqa: F401  puts T1DMSIM on sys.path, which its padova import needs
from T1DMSIM.simulator import BG_CLAMP_MIN

from config import (
    D_MODEL, N_LAYERS, N_HEADS, HEAD_DIM, FFN_DIM,
    PATCH_DIM, PATCH_SIZE, PREDICTION_PATCHES,
    ROPE_BASE, BG_HEAD_HIDDEN, N_SPREADS, BG_HEAD_INIT_SCALE,
    TIME_PROBE_ENABLED, TIME_PROBE_HIDDEN, TIME_PROBE_DETACH, TIME_PROBE_INIT_SCALE,
    TIME_PROBE_N_BINS, SPREAD_TIE_BETA,
)
from utils import assemble_quantiles, forecast_step_weights, step_states


class RMSNorm(nn.Module):
    """``x / sqrt(mean(x², dim=-1) + eps) * weight``; no mean subtraction, no bias."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``(..., dim)`` → same shape."""
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        return (x / rms) * self.weight


def build_rope_cache(
    seq_len: int,
    head_dim: int,
    base: int = ROPE_BASE,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """RoPE cos and sin tables, each ``(seq_len, head_dim)``; ``head_dim`` must be even."""
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=device).float() / half))
    positions = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(positions, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """RoPE on Q or K, shape kept.

    x: ``(B, n_heads, T, head_dim)``; cos/sin: ``(T, head_dim)``.
    """
    B, H, T, D = x.shape
    half = D // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    x_rot = torch.cat([-x2, x1], dim=-1)
    c = cos.unsqueeze(0).unsqueeze(0)
    s = sin.unsqueeze(0).unsqueeze(0)
    return x * c + x_rot * s


def attention_weights(
    q: torch.Tensor, k: torch.Tensor, attn_mask: torch.Tensor,
) -> torch.Tensor:
    """Softmax attention weights ``(B, H, T, T)``, recomputed because SDPA never returns them."""
    logits = (q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
    return torch.softmax(logits.masked_fill(~attn_mask, float('-inf')), dim=-1)


class TemporalSelfAttention(nn.Module):
    """Multi-head self-attention over the patch axis.

    QK-norm bounds the logits through the deep stack; RoPE supplies relative position.
    """

    def __init__(self) -> None:
        super().__init__()
        self.w_q = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.w_k = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.w_v = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.w_o = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.q_norm = RMSNorm(HEAD_DIM)
        self.k_norm = RMSNorm(HEAD_DIM)
        # Diagnostic tap, off by default; None keeps export and training unaffected.
        self.attn_sink: list[torch.Tensor] | None = None

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor | None,
        rope_sin: torch.Tensor | None,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        """``(B, T, D_MODEL)`` in and out.

        attn_mask: bool, True = attend; ``(T, T)`` shared or ``(B, 1, T, T)`` per sample.
        rope_cos/sin: ``(T, HEAD_DIM)``, or None to build here.
        """
        B, T, D = x.shape
        assert D == D_MODEL, f"Expected D_MODEL={D_MODEL}, got {D}"

        # SDPA wants the head axis ahead of T: (B, H, T, head_dim).
        q = self.w_q(x).view(B, T, N_HEADS, HEAD_DIM).transpose(1, 2)
        k = self.w_k(x).view(B, T, N_HEADS, HEAD_DIM).transpose(1, 2)
        v = self.w_v(x).view(B, T, N_HEADS, HEAD_DIM).transpose(1, 2)

        # QK-norm BEFORE RoPE, so the rotation cannot undo the normalized norms.
        q = self.q_norm(q)
        k = self.k_norm(k)

        if rope_cos is None or rope_sin is None:
            cos, sin = build_rope_cache(T, HEAD_DIM, device=x.device, dtype=x.dtype)
        else:
            cos, sin = rope_cos, rope_sin
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # A bare (B,T,T) mask must never arrive: broadcasting would land B on the head axis.
        assert attn_mask.dim() in (2, 4), (
            f"attn_mask must be (T, T) or (B, 1, T, T), got "
            f"{tuple(attn_mask.shape)}"
        )
        if self.attn_sink is not None:
            self.attn_sink.append(attention_weights(q, k, attn_mask))
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.transpose(1, 2).contiguous().view(B, T, D_MODEL)
        return self.w_o(out)


class SwiGLUFFN(nn.Module):
    """SwiGLU FFN, no biases: ``(SiLU(x @ W1) ⊙ (x @ W3)) @ W2``; ``(B, T, D_MODEL)`` in and out."""

    def __init__(self) -> None:
        super().__init__()
        self.w1 = nn.Linear(D_MODEL, FFN_DIM, bias=False)
        self.w3 = nn.Linear(D_MODEL, FFN_DIM, bias=False)
        self.w2 = nn.Linear(FFN_DIM, D_MODEL, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = F.silu(self.w1(x))
        value = self.w3(x)
        return self.w2(gate * value)


class TransformerBlock(nn.Module):
    """Pre-norm block: ``x + attn(norm1(x))`` then ``x + ffn(norm2(x))``; two residual writes."""

    def __init__(self) -> None:
        super().__init__()
        self.norm1 = RMSNorm(D_MODEL)
        self.attn = TemporalSelfAttention()
        self.norm2 = RMSNorm(D_MODEL)
        self.ffn = SwiGLUFFN()

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor | None,
        rope_sin: torch.Tensor | None,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), rope_cos, rope_sin, attn_mask)
        x = x + self.ffn(self.norm2(x))
        return x

class T1DMAI(nn.Module):
    """BG forecaster in Kovatchev RISK space; it never leaves risk space, inference emits mg/dL.

    bg_head emits a median delta plus spreads per horizon step; assemble_quantiles anchors them
    at f(anchor_bg).
    """

    def __init__(self) -> None:
        super().__init__()

        # Masked bg z=0 is a legal reading, not a sentinel; the bg_masked feat announces it.
        self.patch_embed = nn.Linear(PATCH_DIM, D_MODEL)

        self.blocks = nn.ModuleList([TransformerBlock() for _ in range(N_LAYERS)])

        self.final_norm = RMSNorm(D_MODEL)

        # FROZEN layout (graph cut): col 0 = median delta, 1..N = tau>.5 spreads, N+1.. = tau<.5.
        self.bg_head = nn.Sequential(
            nn.Linear(D_MODEL, BG_HEAD_HIDDEN), nn.SiLU(),
            nn.Linear(BG_HEAD_HIDDEN, BG_HEAD_HIDDEN), nn.SiLU(),
            nn.Linear(BG_HEAD_HIDDEN, 1 + 2 * N_SPREADS),
        )

        # Free (P*S, P+1) node-to-step map, started at the cubic B-spline; no RNG draw.
        self.step_weight = nn.Parameter(forecast_step_weights())

        # β travels in the state dict: the exporter reads it; a checkpoint without it won't load.
        self.register_buffer('spread_tie_beta', torch.tensor(float(SPREAD_TIE_BETA)))
        # Marks the √-distance spread growth (§8.1): a checkpoint trained without it won't load.
        self.register_buffer('spread_growth', torch.tensor(1.0))

        # Built under saved/restored RNG state so its draws consume ZERO of the init stream.
        if TIME_PROBE_ENABLED:
            _rng_state = torch.random.get_rng_state()
            self.time_head = nn.Sequential(
                nn.Linear(D_MODEL, TIME_PROBE_HIDDEN), nn.SiLU(),
                nn.Linear(TIME_PROBE_HIDDEN, TIME_PROBE_N_BINS),
            )
            torch.random.set_rng_state(_rng_state)
        else:
            self.time_head = None

        self._init_weights()

    def _init_weights(self) -> None:
        """``base_std`` is GPT-2's 0.02 at d_model=512 and scales as ``1/sqrt(d_model)``."""
        # sqrt(1.0) is exactly 1.0 in IEEE 754: bit-identical to the literal 0.02 at d_model=512.
        base_std = 0.02 * math.sqrt(512.0 / D_MODEL)
        time_modules = set(self.time_head.modules()) if self.time_head is not None else set()
        for module in self.modules():
            if module in time_modules:
                continue
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=base_std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        # Two residual writes per block, so the rescale is 1/sqrt(2*N_LAYERS); else Muon explodes.
        residual_init_std = base_std / math.sqrt(2 * N_LAYERS)
        for block in self.blocks:
            nn.init.normal_(block.attn.w_o.weight, mean=0.0, std=residual_init_std)  # type: ignore
            nn.init.normal_(block.ffn.w2.weight, mean=0.0, std=residual_init_std)  # type: ignore

        # Tiny final weight, zero bias -> median delta ~0 at step 0; init median is f(persistence).
        final = self.bg_head[-1]  # pyright: ignore[reportIndexIssue]
        nn.init.normal_(final.weight, mean=0.0, std=BG_HEAD_INIT_SCALE)
        nn.init.zeros_(final.bias)

        # LAST, so every forecast-weight RNG draw above matches a model built without the probe.
        if self.time_head is not None:
            for module in self.time_head.modules():
                if isinstance(module, nn.Linear):
                    nn.init.normal_(module.weight, mean=0.0, std=base_std)
                    nn.init.zeros_(module.bias)
            tfinal = self.time_head[-1]
            nn.init.normal_(tfinal.weight, mean=0.0, std=TIME_PROBE_INIT_SCALE)
            nn.init.zeros_(tfinal.bias)

    def forward(
        self,
        patches: torch.Tensor,
        attn_mask: torch.Tensor,
        anchor_bg: torch.Tensor,
        return_time: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """
        patches (B, T, PATCH_DIM), the horizon its last PREDICTION_PATCHES. anchor_bg: (B,)
        mg/dL, detached before f. Returns q_tau (B, P, S, N_QUANTILES) and median (B, P, S),
        risk space; return_time appends (B, P, TIME_PROBE_N_BINS) logits or None.
        """
        B, T, _ = patches.shape
        P = PREDICTION_PATCHES
        assert anchor_bg.shape == (B,), (
            f"anchor_bg must be (B,)=({B},), got {tuple(anchor_bg.shape)}"
        )
        # Physical floor: a z-space or risk-space batch fails it at its minimum.
        assert bool((anchor_bg >= BG_CLAMP_MIN - 1e-3).all()), (
            "anchor_bg below BG_CLAMP_MIN — non-mg/dL value routed into the anchor"
        )

        x = self.patch_embed(patches)

        rope_cos, rope_sin = build_rope_cache(T, HEAD_DIM, device=x.device, dtype=x.dtype)

        # A per-sample (B,T,T) mask gains the head axis here, else B lands on the head axis.
        assert attn_mask.dtype == torch.bool, (
            f"attn_mask must be bool (True = attend), got {attn_mask.dtype}"
        )
        if attn_mask.dim() == 3:
            attn_mask = attn_mask.unsqueeze(1)
            assert attn_mask.dim() == 4, (
                f"per-sample mask must be (B, 1, T, T), got {tuple(attn_mask.shape)}"
            )

        for block in self.blocks:
            x = block(x, rope_cos, rope_sin, attn_mask)

        x = self.final_norm(x)

        # The collate left-pads, so the horizon is the last P patches of every row.
        h_steps = step_states(x, self.step_weight)       # (B, P, PATCH_SIZE, D_MODEL)
        head_raw = self.bg_head(h_steps)
        assert head_raw.shape == (
            B, P, PATCH_SIZE, 1 + 2 * N_SPREADS
        ), f"head_raw shape {tuple(head_raw.shape)} unexpected"

        q_tau, median = assemble_quantiles(
            head_raw, anchor_bg.detach(), tie_beta=self.spread_tie_beta)
        if not return_time:
            return q_tau, median
        time_pred = None
        if self.time_head is not None:
            # Every horizon patch's state, no mean-pool, forces it to encode the absolute clock.
            pred = x[:, T - P:]
            h = pred if not TIME_PROBE_DETACH else pred.detach()
            time_pred = self.time_head(h)
        return q_tau, median, time_pred

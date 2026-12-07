"""Forward-input fixtures for the forecast contract: forward(patches, attn_mask, anchor_bg) ->
(q_tau, median). patches (B,T,PATCH_DIM); attn_mask (B,T,T) bool, T<=MAX_SEQ_LEN; anchor_bg (B,)
mg/dL. Both fixtures withhold feat 0 on flagged patches and write the bg_masked bit into all
PATCH_SIZE step-major columns, as ``data._build_sample`` does."""

from typing import Sequence

import torch

from config import (
    MIN_CONTEXT_PATCHES,
    N_INPUT_FEATURES,
    NON_MASKABLE_FEATS,
    PATCH_DIM,
    PREDICTION_PATCHES,
)
from data import BG_MASKED_FEAT
import utils


def announce(patches: torch.Tensor, masked: torch.Tensor) -> torch.Tensor:
    """Withhold feat 0, set the bg_masked bit on ``masked`` (B, T) patches, in place."""
    # ``patches[..., f::N]`` is a strided VIEW, so these writes land in ``patches``
    for feat in NON_MASKABLE_FEATS:
        patches[..., feat::N_INPUT_FEATURES][masked] = 0.0
    bit = patches[..., BG_MASKED_FEAT::N_INPUT_FEATURES]
    bit[masked] = 1.0
    bit[~masked] = 0.0
    return patches


def right_edge_inputs(
    B: int = 2, n_ctx: int | None = None,
    anchor_mgdl: float = 120.0, seed: int | None = None,
    all_true_mask: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(patches, attn_mask, anchor_bg)``; the horizon is the last ``PREDICTION_PATCHES``,
    ``anchor_bg`` (B,) mg/dL."""
    return gap_inputs([[] for _ in range(B)], n_ctx, anchor_mgdl, seed, all_true_mask)


def gap_inputs(
    gaps_per_row: Sequence[Sequence[int]], n_ctx: int | None = None,
    anchor_mgdl: float = 120.0, seed: int | None = None,
    all_true_mask: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(patches, attn_mask, anchor_bg)`` with CGM-gap context patches flagged per batch row.

    A gap is bit-only context: withheld bg, no head row; the last context patch is never one.
    """
    if n_ctx is None:
        n_ctx = MIN_CONTEXT_PATCHES
    B = len(gaps_per_row)
    T = n_ctx + PREDICTION_PATCHES
    gen = None
    if seed is not None:
        gen = torch.Generator().manual_seed(seed)
    patches = torch.randn(B, T, PATCH_DIM, generator=gen)
    masked = torch.zeros(B, T, dtype=torch.bool)
    masked[:, n_ctx:] = True
    for b, gaps in enumerate(gaps_per_row):
        assert all(0 <= g < n_ctx - 1 for g in gaps), "a gap must sit left of the anchor patch"
        masked[b, list(gaps)] = True
    announce(patches, masked)
    if all_true_mask:
        attn_mask = torch.ones(T, T, dtype=torch.bool)
    else:
        attn_mask = utils.create_attention_mask_from_visible(~masked)
    return patches, attn_mask, torch.full((B,), float(anchor_mgdl))

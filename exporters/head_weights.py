"""``bg_head`` dumped beside the graph, so a consumer reproduces ``head_raw`` from ``hidden``.
A silently mismatched head is a plausible forecast, not an error — check the digest at load."""

from __future__ import annotations

import hashlib
import os
from typing import Any

import torch

import config as cfg
from utils import spread_growth_table


# bg_head = Sequential(Linear,SiLU,Linear,SiLU,Linear): 0/2/4 weights, renamed l0/l1/l2 in file.
_LINEARS = (("l0", 0), ("l1", 2), ("l2", 4))


def head_tensors(model) -> "list[tuple[str, torch.Tensor]]":
    """FILE ORDER: each Linear's weight and bias, step_weight (P*S, P+1), spread_growth (P*S, 2N).
    Weights stay torch ``(out, in)`` row-major; spread_growth is the normalized table of §8.1."""
    out: list[tuple[str, torch.Tensor]] = []
    for name, idx in _LINEARS:
        lin = model.bg_head[idx]
        out.append((f"{name}.weight", lin.weight.detach().float().contiguous()))
        out.append((f"{name}.bias", lin.bias.detach().float().contiguous()))
    out.append(("step_weight", model.step_weight.detach().float().contiguous()))
    growth = spread_growth_table(model.spread_growth.detach().double())
    out.append(("spread_growth", growth.reshape(-1, growth.shape[-1]).float().contiguous()))
    return out


def write_head_weights(model, path: str) -> dict[str, Any]:
    """Write the flat fp32 head file; returns the descriptor's ``head`` block."""
    tensors = head_tensors(model)
    blob = b"".join(t.numpy().astype("<f4").tobytes(order="C") for _n, t in tensors)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(blob)
    return {
        "file": os.path.basename(path),
        "dtype": "fp32",
        "byte_order": "little",
        "layout": "flat C-contiguous tensors concatenated in the order listed below",
        "activation": "silu",
        "sha256": hashlib.sha256(blob).hexdigest(),
        "bytes": len(blob),
        "d_model": int(cfg.D_MODEL),
        "hidden": int(cfg.BG_HEAD_HIDDEN),
        "out_dim": int(1 + 2 * cfg.N_SPREADS),
        "tensors": [{"name": n, "shape": list(t.shape)} for n, t in tensors],
        "note": "head_raw[b,p,s,:] = l2(silu(l1(silu(l0(H[b,p,s]))))), H the step state "
                "of step s of horizon patch p: row p*S+s of step_weight applied to the "
                "last PREDICTION_PATCHES + 1 rows of hidden; spread_growth row p*S+s is "
                "that step's per-level spread growth, columns [.75 .9 .95 | .25 .1 .05]",
    }

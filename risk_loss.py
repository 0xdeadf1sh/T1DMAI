"""Risk-space BG loss: pinball + (DILATE mixed with MSE), Kendall-Gal weighted.

The supervised set is the window's trailing ``PREDICTION_PATCHES``."""

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

import config
from dilate import dilate_loss
from dts_grid import (DTS_LOW_CLAMP_MGDL, DTS_OVERESTIMATE_COEFF, DTS_UNDERESTIMATE_COEFF,
                      DTS_ZONE_EDGES)
from utils import _KOVATCHEV_OFFSET, _KOVATCHEV_POWER, _KOVATCHEV_SCALE, kovatchev_f_target


class KendallGalWeighting(nn.Module):
    """The two 0-d Kendall-Gal log-σ (Kendall, Gal & Cipolla, CVPR 2018).

    Off ``model``, so ModelEMA never sees them; own AdamW group, weight_decay 0, never Muon.
    """

    _CLAMP_LO: float = -7.0
    _CLAMP_HI: float = 7.0

    def __init__(self) -> None:
        super().__init__()
        init = float(config.KENDALL_LOGVAR_INIT)
        self.log_sigma_Q = nn.Parameter(torch.zeros(()) + init)
        self.log_sigma_D = nn.Parameter(torch.zeros(()) + init)

    def clamped(self) -> Tuple[torch.Tensor, torch.Tensor]:
        lo, hi = self._CLAMP_LO, self._CLAMP_HI
        return (self.log_sigma_Q.clamp(lo, hi), self.log_sigma_D.clamp(lo, hi))


# τ rebuild per call = host->device copy; cached tensor is bit-identical to a fresh one.
_TAU_CACHE: Dict[Tuple, torch.Tensor] = {}


def pinball_loss(
    q_tau: torch.Tensor,
    y_risk: torch.Tensor,
    levels: Tuple[float, ...],
) -> torch.Tensor:
    """``ρ_τ(a,b) = (a-b)·(τ - 1[a<b])``, risk space, mean over (patch, step, τ).

    q_tau ``(B,P,S,Q)`` ascending τ; y_risk ``(B,P,S)``."""
    assert q_tau.dim() == 4, f"q_tau must be (B,P,S,Q), got {tuple(q_tau.shape)}"
    assert y_risk.dim() == 3, f"y_risk must be (B,P,S), got {tuple(y_risk.shape)}"
    assert q_tau.shape[:3] == y_risk.shape, (
        f"q_tau {tuple(q_tau.shape)} and y_risk {tuple(y_risk.shape)} "
        "must share (B,P,S)"
    )
    assert q_tau.shape[-1] == len(levels), (
        f"q_tau has {q_tau.shape[-1]} quantiles but {len(levels)} levels given"
    )

    tau_key = (levels, q_tau.dtype, q_tau.device)
    tau = _TAU_CACHE.get(tau_key)
    if tau is None:
        tau = torch.as_tensor(levels, dtype=q_tau.dtype, device=q_tau.device)
        _TAU_CACHE[tau_key] = tau
    a = y_risk.unsqueeze(-1)
    b = q_tau
    diff = a - b
    rho = diff * (tau - (diff < 0).to(q_tau.dtype))
    return rho.mean()


def mse_loss(median: torch.Tensor, y_risk: torch.Tensor) -> torch.Tensor:
    """``mean (median − y_risk)²`` over every (patch, step), risk space; both ``(B,P,S)``."""
    assert median.dim() == 3, f"median must be (B,P,S), got {tuple(median.shape)}"
    assert median.shape == y_risk.shape, (
        f"median {tuple(median.shape)} and y_risk {tuple(y_risk.shape)} must match"
    )
    return ((median - y_risk) ** 2).mean()


def _log_bg(r: torch.Tensor) -> torch.Tensor:
    """ln(mg/dL) of risk-space ``r``, differentiable; floored at ln 2 so pow's grad stays finite."""
    base = (r / _KOVATCHEV_SCALE + _KOVATCHEV_OFFSET).clamp(min=math.log(2.0) ** _KOVATCHEV_POWER)
    return base.pow(1.0 / _KOVATCHEV_POWER)


def dts_loss(median: torch.Tensor, y_risk: torch.Tensor) -> torch.Tensor:
    """Mean of ``|DTS risk| + Σ_k sigmoid((|DTS risk| - edge_k)/DTS_ZONE_TEMP)``, risk-space in.

    The staircase prices each zone crossing at ~1; |risk| keeps a gradient inside a zone."""
    assert median.shape == y_risk.shape, (
        f"median {tuple(median.shape)} and y_risk {tuple(y_risk.shape)} must match"
    )
    floor = math.log(DTS_LOW_CLAMP_MGDL)
    lt_raw, lm = _log_bg(y_risk), _log_bg(median)
    # Grid's 50 mg/dL clamp on the median only when truth is also below it: else no grad upward.
    lm = torch.where(lt_raw < floor, lm.clamp(min=floor), lm)
    d = lm - lt_raw.clamp(min=floor)
    risk = torch.where(d > 0, DTS_OVERESTIMATE_COEFF * d, -DTS_UNDERESTIMATE_COEFF * d)
    edges = torch.as_tensor(DTS_ZONE_EDGES, dtype=risk.dtype, device=risk.device)
    stair = torch.sigmoid((risk.unsqueeze(-1) - edges) / float(config.DTS_ZONE_TEMP)).sum(-1)
    return (risk + stair).mean()


# (p,s,device) keys whose monotonicity sentinel ran; sort+equal force a host sync, cached once.
_PATCH_MAJOR_PROBE_VERIFIED: set = set()


def _to_patch_major(x: torch.Tensor) -> torch.Tensor:
    """(N, P, S) -> (N, P*S) patch-major: patch ``p`` step ``s`` lands at ``p*S + s``.

    DILATE's alignment needs time monotone along axis 1; a P/S transpose scrambles time with
    no shape error."""
    assert x.dim() == 3, f"expected (N,P,S), got {tuple(x.shape)}"
    b, p, s = x.shape
    flat = x.reshape(b, p * s)
    # The P/S-swap guard: a constructed arange must stay sorted through the reshape.
    probe_key = (p, s, x.device)
    if probe_key not in _PATCH_MAJOR_PROBE_VERIFIED:
        probe = (
            torch.arange(p, device=x.device).view(p, 1) * s
            + torch.arange(s, device=x.device).view(1, s)
        ).reshape(p * s)
        assert torch.equal(probe, torch.sort(probe).values), (
            "patch-major flatten is not time-monotone — P/S order is wrong"
        )
        _PATCH_MAJOR_PROBE_VERIFIED.add(probe_key)
    return flat


def mse_alpha_at(step: Optional[int]) -> float:
    """MSE_ALPHA at a training step: 1 through the hold, cosine to MSE_ALPHA over the ramp.

    soft-DTW is strongly concave at a flat median, where an untrained model starts; MSE first
    gives the median shape. ``None`` (validation, finetune) is the target MSE_ALPHA.
    """
    target = float(config.MSE_ALPHA)
    hold, ramp = int(config.MSE_ALPHA_HOLD_STEPS), int(config.MSE_ALPHA_RAMP_STEPS)
    assert hold >= 0 and ramp >= 0, f"MSE_ALPHA hold/ramp must be >= 0, got {hold}/{ramp}"
    if step is None or step >= hold + ramp:
        return target
    if step < hold:
        return 1.0
    w = 0.5 * (1.0 + math.cos(math.pi * (step - hold) / ramp))
    return target + (1.0 - target) * w


def risk_total_loss(
    q_tau: torch.Tensor,
    median: torch.Tensor,
    true_bg_mgdl: torch.Tensor,
    weighting: KendallGalWeighting,
    step: Optional[int] = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Pinball + DILATE/MSE on the forecast, Kendall-Gal weighted; target f-transformed once.

    q_tau (B,P,S,Q) and median (B,P,S) in risk space; true_bg_mgdl (B,P,S) in mg/dL. DILATE
    runs on the MEDIAN, patch-major. ``L_C`` (mean squared second difference) is added OUTSIDE
    the fusion. ``step`` schedules MSE_ALPHA (``mse_alpha_at``)."""
    assert q_tau.dim() == 4, f"q_tau must be (B,P,S,Q), got {tuple(q_tau.shape)}"
    assert median.dim() == 3, f"median must be (B,P,S), got {tuple(median.shape)}"
    assert true_bg_mgdl.shape == median.shape, (
        f"true_bg_mgdl {tuple(true_bg_mgdl.shape)} must match median "
        f"{tuple(median.shape)}"
    )
    assert q_tau.shape[:3] == median.shape, (
        f"q_tau {tuple(q_tau.shape)} and median {tuple(median.shape)} "
        "must share (B,P,S)"
    )

    median_loss = config.MEDIAN_LOSS
    assert median_loss in ("dilate", "dts"), f"MEDIAN_LOSS must be dilate|dts, got {median_loss!r}"
    # dts: alpha 1 skips DILATE; the MSE branch below is then swapped out.
    alpha = 1.0 if median_loss == "dts" else mse_alpha_at(step)
    assert 0.0 <= alpha <= 1.0, f"MSE_ALPHA must be in [0, 1], got {alpha}"

    # (b)->(c) target bridge, EXACTLY ONCE, shared by every term.
    y_risk = kovatchev_f_target(true_bg_mgdl)

    loss_Q = pinball_loss(q_tau, y_risk, config.QUANTILE_LEVELS)

    lam = float(config.CURVATURE_LAMBDA)
    assert lam >= 0.0, f"CURVATURE_LAMBDA must be non-negative, got {lam}"
    m_flat = _to_patch_major(median)
    y_flat = _to_patch_major(y_risk)
    loss_C = median.new_zeros(())
    if lam > 0.0:
        d2 = m_flat[:, 2:] - 2.0 * m_flat[:, 1:-1] + m_flat[:, :-2]
        loss_C = (d2 ** 2).mean()
    loss_D = loss_D_shape = loss_D_tdi = median.new_zeros(())
    if alpha < 1.0:
        loss_D, loss_D_shape, loss_D_tdi = dilate_loss(
            m_flat, y_flat, alpha=config.DILATE_ALPHA, gamma=config.DILATE_GAMMA)

    if median_loss == "dts":
        loss_M = median.new_zeros(())
        loss_DTS = dts_loss(median, y_risk)
        loss_DR = loss_DTS
    else:
        loss_M = (mse_loss(median, y_risk) if alpha > 0.0
                  else median.new_zeros(()))
        loss_DTS = median.new_zeros(())
        loss_DR = (1.0 - alpha) * loss_D + alpha * loss_M

    log_sigma_Q, log_sigma_D = weighting.clamped()
    total = (0.5 * torch.exp(-2.0 * log_sigma_Q) * loss_Q + log_sigma_Q
             + 0.5 * torch.exp(-2.0 * log_sigma_D) * loss_DR + log_sigma_D
             + lam * loss_C)

    components: Dict[str, torch.Tensor] = {
        "loss_Q": loss_Q.detach(),
        "loss_D": loss_D.detach(),
        "loss_C": loss_C.detach(),
        "loss_M": loss_M.detach(),
        "loss_DTS": loss_DTS.detach(),
        "loss_D_shape": loss_D_shape.detach(),
        "loss_D_tdi": loss_D_tdi.detach(),
        "log_sigma_Q": log_sigma_Q.detach(),
        "log_sigma_D": log_sigma_D.detach(),
        "mse_alpha": torch.tensor(alpha),
    }
    return total, components

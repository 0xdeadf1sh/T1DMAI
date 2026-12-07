"""The forecast objective: every (patch, step) of the horizon is supervised exactly once.

There are no padded head rows and no span buckets, so the loss reduces over the dense
``(B, PREDICTION_PATCHES, PATCH_SIZE)`` block and DILATE is one call at ``H = P * S``.
"""

import torch

from config import PATCH_SIZE, PREDICTION_PATCHES, QUANTILE_LEVELS
from model import T1DMAI
from risk_loss import KendallGalWeighting, mse_loss, pinball_loss, risk_total_loss
from tests.forward_inputs import gap_inputs, right_edge_inputs

P, S = PREDICTION_PATCHES, PATCH_SIZE


def _targets(B: int, seed: int = 0) -> torch.Tensor:
    """``(B, P, S)`` raw mg/dL targets."""
    g = torch.Generator().manual_seed(seed)
    return 70.0 + 130.0 * torch.rand(B, P, S, generator=g)


def _fan(B: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """A differentiable ascending ``(q_tau, median)`` pair, ``q_tau`` the leaf."""
    g = torch.Generator().manual_seed(seed)
    centre = torch.randn(B, P, S, 1, generator=g)
    offs = torch.tensor(QUANTILE_LEVELS) - 0.5
    q_tau = (centre + offs).requires_grad_(True)
    median = q_tau[..., QUANTILE_LEVELS.index(0.5)]
    return q_tau, median


def test_every_horizon_step_carries_gradient():
    B = 5
    q_tau, median = _fan(B, seed=2)
    total, comps = risk_total_loss(q_tau, median, _targets(B, seed=1), KendallGalWeighting())
    total.backward()
    grad = q_tau.grad
    assert grad is not None and torch.isfinite(grad).all()
    per_step = grad.abs().sum(dim=-1)                    # (B, P, S)
    assert (per_step > 0).all(), "a horizon step received no gradient"
    assert not any(k.startswith(('loss_D_L', 'n_spans', 'n_masked')) for k in comps), (
        f"span-bucket components survive: {sorted(comps)}")
    print(f"\n[DUMP] dense gradient | min per-step |grad| {float(per_step.min()):.3e}; "
          f"components {sorted(comps)} ✓")


def test_pinball_is_the_dense_mean_over_patch_step_tau():
    from utils import kovatchev_f_target

    B = 4
    q_tau, _ = _fan(B, seed=6)
    y_risk = kovatchev_f_target(_targets(B, seed=5))
    tau = torch.tensor(QUANTILE_LEVELS)
    diff = y_risk.unsqueeze(-1) - q_tau.detach()
    ref = (diff * (tau - (diff < 0).float())).mean()
    got = pinball_loss(q_tau.detach(), y_risk, QUANTILE_LEVELS)
    assert torch.allclose(got, ref, atol=1e-7), f"pinball {float(got)} != dense mean {float(ref)}"

    _total, comps = risk_total_loss(q_tau, q_tau[..., QUANTILE_LEVELS.index(0.5)],
                                    _targets(B, seed=5), KendallGalWeighting())
    assert torch.allclose(comps['loss_Q'], ref, atol=1e-7)


def test_mse_alpha_one_is_the_dense_mse_and_skips_dilate(monkeypatch):
    import config
    from utils import kovatchev_f_target
    monkeypatch.setattr(config, 'MEDIAN_LOSS', 'dilate')
    monkeypatch.setattr(config, 'MSE_ALPHA', 1.0)
    B = 6
    true_bg = _targets(B, seed=1)

    q_tau, median = _fan(B, seed=2)
    total, comps = risk_total_loss(q_tau, median, true_bg, KendallGalWeighting())
    total.backward()
    y_risk = kovatchev_f_target(true_bg)
    dense = ((median.detach() - y_risk) ** 2).mean()
    assert torch.allclose(comps['loss_M'], dense, atol=1e-6), (
        f"loss_M {float(comps['loss_M']):.6f} != dense MSE {float(dense):.6f}")
    assert torch.allclose(mse_loss(median.detach(), y_risk), dense, atol=1e-6)
    assert float(comps['loss_D']) == 0.0
    print(f"\n[DUMP] mse | loss_M={float(comps['loss_M']):.4f} == dense, loss_D skipped ✓")


def test_mse_exact_fit_is_exact_zero_with_a_finite_gradient(monkeypatch):
    import config
    from utils import kovatchev_f_target
    monkeypatch.setattr(config, 'MEDIAN_LOSS', 'dilate')
    monkeypatch.setattr(config, 'MSE_ALPHA', 1.0)
    true_bg = _targets(3, seed=3)

    offs = torch.tensor(QUANTILE_LEVELS) - 0.5
    y_risk = kovatchev_f_target(true_bg)
    q_fit = (y_risk.unsqueeze(-1) + offs).requires_grad_(True)
    m_fit = q_fit[..., QUANTILE_LEVELS.index(0.5)]
    assert torch.equal(m_fit, y_risk)
    total_fit, comps_fit = risk_total_loss(q_fit, m_fit, true_bg, KendallGalWeighting())
    assert float(comps_fit['loss_M']) == 0.0
    total_fit.backward()
    assert torch.isfinite(q_fit.grad).all(), "exact fit leaked a non-finite gradient"


def test_dilate_runs_once_over_the_whole_horizon(monkeypatch):
    """One ``dilate_loss`` call per loss, on ``(B, P*S)`` patch-major inputs."""
    import config
    import risk_loss
    monkeypatch.setattr(config, 'MEDIAN_LOSS', 'dilate')
    monkeypatch.setattr(config, 'MSE_ALPHA', 0.0)
    calls: list[tuple[int, ...]] = []
    real = risk_loss.dilate_loss

    def spy(m, y, **kw):
        calls.append(tuple(m.shape))
        assert m.shape == y.shape
        return real(m, y, **kw)

    monkeypatch.setattr(risk_loss, 'dilate_loss', spy)
    B = 4
    q_tau, median = _fan(B, seed=8)
    total, comps = risk_total_loss(q_tau, median, _targets(B, seed=9), KendallGalWeighting())
    assert calls == [(B, P * S)], f"dilate_loss calls {calls}"
    for key in ('loss_D', 'loss_D_shape', 'loss_D_tdi'):
        assert torch.isfinite(comps[key]), f"{key} is {float(comps[key])}"
    assert float(comps['loss_M']) == 0.0
    assert torch.isfinite(total)
    print(f"\n[DUMP] dilate | one call at H={P * S}; loss_D={float(comps['loss_D']):.4f} ✓")


def test_model_forecast_loss_is_finite_with_and_without_context_gaps():
    torch.manual_seed(0)
    model = T1DMAI().train()
    n_ctx = 16
    for name, inputs in (
        ('forecast', right_edge_inputs(4, n_ctx=n_ctx, seed=21)),
        ('gaps', gap_inputs([[], [3], [5, 6], [0, 9]], n_ctx, seed=22)),
    ):
        patches, attn, anchor_bg = inputs
        model.zero_grad(set_to_none=True)
        q_tau, median = model(patches, attn, anchor_bg)
        assert median.shape == (4, P, S)
        total, comps = risk_total_loss(q_tau, median, _targets(4, seed=4), KendallGalWeighting())
        total.backward()
        assert torch.isfinite(total), f"{name}: total {float(total)}"
        for key, v in comps.items():
            assert torch.isfinite(v), f"{name}: {key} is {float(v)}"
        grads = [p.grad for n, p in model.named_parameters()
                 if p.grad is not None and not n.startswith('time_head.')]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        print(f"\n[DUMP] objective ({name}) | total={float(total.detach()):.4f} finite ✓")

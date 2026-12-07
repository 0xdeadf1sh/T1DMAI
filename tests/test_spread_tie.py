"""SPEC/inference.md §8.1: band offsets = span-mean spread × g(step) × (1 + β·|Δm|)."""

import math

import pytest
import torch
import torch.nn.functional as F


def _offsets(q, median_idx):
    m = q[..., median_idx].unsqueeze(-1)
    return q[..., median_idx + 1:] - m, m - q[..., :median_idx].flip(-1)


def _g(n):
    root = [math.sqrt(j + 1) for j in range(n)]
    mean = sum(root) / n
    return torch.tensor([r / mean for r in root], dtype=torch.float64)


def test_tied_offsets_are_horizon_mean_times_growth_times_median_scale():
    from utils import assemble_quantiles
    from config import QUANTILE_LEVELS, N_SPREADS, BG_QUANTILE_SPREAD_MIN

    torch.manual_seed(3)
    B, P, S, beta = 2, 4, 6, 0.7
    head_raw = torch.randn(B, P, S, 1 + 2 * N_SPREADS)
    anchor = torch.tensor([120.0, 70.0])
    q, _ = assemble_quantiles(head_raw, anchor, tie_beta=torch.tensor(beta))
    up, dn = _offsets(q, QUANTILE_LEVELS.index(0.5))

    spread = F.softplus(head_raw[..., 1:]) + BG_QUANTILE_SPREAD_MIN
    scale = 1.0 + beta * head_raw[..., 0].abs()
    grow = _g(P * S).view(P, S).float()
    for b in range(B):
        mean = spread[b].mean(dim=(0, 1))
        k = (grow * scale[b]).unsqueeze(-1)
        assert torch.allclose(up[b], mean[:N_SPREADS].cumsum(-1) * k, atol=1e-5)
        assert torch.allclose(dn[b], mean[N_SPREADS:].cumsum(-1) * k, atol=1e-5)
    assert (q.diff(dim=-1) > 0).all(), "the tied fan stays strictly ascending"
    print("\n[DUMP] spread tie | offsets = horizon-mean cumsum × g × (1+β|Δm|) ✓")


def test_growth_profile_opens_from_the_origin():
    from utils import _spread_growth

    P, S = 4, 6
    n = P * S
    g = _spread_growth(P, S, torch.float64, torch.device("cpu"))
    assert g.shape == (P, S)
    flat = g.reshape(-1)
    assert torch.allclose(flat, _g(n))
    assert (flat.diff() > 0).all(), "grows away from the forecast origin"
    assert abs(float(flat.mean()) - 1.0) < 1e-12, "g averages 1 over the horizon"
    assert float(flat[-1] / flat[0]) == pytest.approx(math.sqrt(n))
    print(f"\n[DUMP] growth | forecast g {float(flat[0]):.3f} → {float(flat[-1]):.3f}")


def test_forward_grows_the_forecast_band_from_its_origin():
    from utils import assemble_quantiles
    from config import QUANTILE_LEVELS, N_SPREADS

    head_raw = torch.zeros(1, 4, 6, 1 + 2 * N_SPREADS)
    q, _ = assemble_quantiles(head_raw, torch.tensor([120.0]), tie_beta=1.0)
    up, _ = _offsets(q, QUANTILE_LEVELS.index(0.5))
    edge = up[0, ..., -1].reshape(-1)
    assert (edge.diff() > 0).all(), "a flat median's forecast band still widens with the horizon"


def test_growth_and_beta_travel_in_the_state_dict(monkeypatch):
    import model as model_mod

    monkeypatch.setattr(model_mod, "SPREAD_TIE_BETA", 0.5)
    tied = model_mod.T1DMAI()
    assert float(tied.state_dict()["spread_tie_beta"]) == 0.5
    for key in ("spread_tie_beta", "spread_growth"):
        old = {k: v for k, v in tied.state_dict().items() if k != key}
        with pytest.raises(RuntimeError, match=key):
            model_mod.T1DMAI().load_state_dict(old, strict=True)


@pytest.mark.parametrize("key", ["spread_tie_beta", "spread_growth"])
def test_exporter_refuses_a_checkpoint_without_the_marker(tmp_path, key):
    import model as model_mod
    from exporters.modified_forward import load_model

    sd = {k: v for k, v in model_mod.T1DMAI().state_dict().items() if k != key}
    path = tmp_path / "old.pt"
    torch.save({"model_state_dict": sd}, path)
    with pytest.raises(AssertionError, match=key):
        load_model(str(path))

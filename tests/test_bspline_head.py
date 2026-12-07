"""The B-spline step decoder: the weight matrix, the node rule, and the seam statistics.
Every horizon patch's PATCH_SIZE steps are read off one uniform cubic B-spline over the
last context patch and the horizon patches, so a patch edge is an ordinary interior point
of the curve. These tests pin the matrix numerically and measure the edges against it."""

import pytest
import torch

from config import D_MODEL, PATCH_SIZE, PREDICTION_PATCHES, QUANTILE_LEVELS
from tests.forward_inputs import right_edge_inputs

S = PATCH_SIZE
L = PREDICTION_PATCHES
N_CTX = 40
ROWS = 24          # the seam ratios are batch means, not per-row

# Row (i-1)*S+j = step j of patch i. L=4 left-only: j=0,i=1 at u=1-2.5/6, o=-1 clamps onto node0.
PIN_LEFT_END = (0.4376929012345679, 0.5292245370370370, 0.0330825617283950, 0.0, 0.0)
# Mirror: no left node (lo=1, hi=L+1); j=S-1 of i=L at u=2.5/6, o=+2 clamps onto right node L+1.
PIN_RIGHT_END = (0.0, 0.0, 0.0330825617283950, 0.5292245370370370, 0.4376929012345679)

_SEAM_STEP = [p * S + S - 1 for p in range(L - 1)]


def _seam_ratios(curve: torch.Tensor) -> "tuple[float, float]":
    """``(mean |step| at the patch edges / interior, same for |slope change|)``.

    ``curve`` is ``(rows, L*S)``. A slope change spans the edge from either side, so both
    second differences touching an edge step count as seam.
    """
    n = curve.shape[1]
    d = curve[:, 1:] - curve[:, :-1]
    dd = d[:, 1:] - d[:, :-1]
    seam = torch.zeros(n - 1, dtype=torch.bool)
    seam[_SEAM_STEP] = True
    curv = torch.zeros(n - 2, dtype=torch.bool)
    for j in _SEAM_STEP:
        curv[j - 1] = True
        if j < n - 2:
            curv[j] = True
    return (
        float(d[:, seam].abs().mean() / d[:, ~seam].abs().mean().clamp_min(1e-12)),
        float(dd[:, curv].abs().mean() / dd[:, ~curv].abs().mean().clamp_min(1e-12)),
    )


@pytest.fixture(scope="module")
def scaled_model():
    """A random model with the head's output layer scaled x100: at BG_HEAD_INIT_SCALE the
    median is flat to 1e-2 risk and the seam ratios would be measuring rounding."""
    from model import T1DMAI
    torch.manual_seed(0)
    m = T1DMAI().eval()
    with torch.no_grad():
        m.bg_head[-1].weight.mul_(100.0)
    for p in m.parameters():
        p.requires_grad_(False)
    return m


@pytest.fixture(scope="module")
def forecast_batch():
    return right_edge_inputs(ROWS, n_ctx=N_CTX, seed=0)


def test_bspline_step_weights_shape_and_rows_sum_to_one():
    from utils import bspline_step_weights

    for span in (1, 2, L, 8):
        for has_left in (False, True):
            for has_right in (False, True):
                W = bspline_step_weights(span, has_left, has_right)
                assert W.shape == (span * S, span + has_left + has_right), (
                    f"L={span} left={has_left} right={has_right} shape {tuple(W.shape)}")
                assert torch.allclose(W.sum(1), torch.ones(span * S), atol=1e-6), (
                    f"L={span} left={has_left} right={has_right} rows do not sum to 1")
    print(f"\n[DUMP] bspline_step_weights | shapes and unit row sums over L in "
          f"(1, 2, {L}, 8) x both ends ✓")


@pytest.mark.skipif(L != 4, reason="the pinned rows are the L=4 matrix")
def test_bspline_step_weights_end_nodes_absorb_the_clamped_weight():
    """The pinned rows: an end node carries its own weight plus the clamped neighbour's."""
    from utils import bspline_step_weights

    left = bspline_step_weights(L, True, False)[0]
    right = bspline_step_weights(L, False, True)[(L - 1) * S + S - 1]
    print(f"\n[DUMP] bspline_step_weights | left-end row {[round(v, 6) for v in left.tolist()]}"
          f" right-end row {[round(v, 6) for v in right.tolist()]}")

    assert torch.allclose(left, torch.tensor(PIN_LEFT_END), atol=1e-6)
    assert torch.allclose(right, torch.tensor(PIN_RIGHT_END), atol=1e-6)


def test_forecast_step_weights_are_the_left_noded_spline():
    """(P*S, P+1): column 0 is the last context patch, and its weight dies along the horizon."""
    from utils import bspline_step_weights, forecast_step_weights

    W = forecast_step_weights()
    assert W.shape == (L * S, L + 1)
    assert torch.equal(W, bspline_step_weights(L, True, False))
    assert torch.allclose(W.sum(1), torch.ones(L * S), atol=1e-6)
    assert (W >= 0).all()
    assert float(W[0, 0]) > 0.0 and float(W[-1, 0]) == 0.0
    assert (W[:, 0].diff() <= 0).all(), "the context node's weight never grows with the horizon"


def test_step_states_read_the_last_context_patch_and_the_horizon_only():
    """Nodes are x[:, T-P-1:]; anything left of them, pad or context, cannot enter."""
    from utils import forecast_step_weights, step_states

    T = 16
    torch.manual_seed(4)
    x = torch.randn(2, T, D_MODEL)
    h = step_states(x)
    assert h.shape == (2, L, S, D_MODEL)

    poisoned = x.clone()
    poisoned[:, :T - L - 1] = 1e6
    h_pois = step_states(poisoned)
    print(f"\n[DUMP] nodes | max|h| = {float(h.abs().max()):.3f}, "
          f"poisoned max|h| = {float(h_pois.abs().max()):.3f}")
    assert torch.equal(h, h_pois)

    W = forecast_step_weights()
    assert torch.allclose(h[0].reshape(L * S, D_MODEL), W @ x[0, T - L - 1:], atol=1e-5)

    # An explicit weight matrix replaces the spline; a wrong shape is refused.
    eye_like = torch.zeros(L * S, L + 1)
    eye_like[:, 0] = 1.0
    h_ctx = step_states(x, eye_like)
    assert torch.allclose(h_ctx, x[:, T - L - 1].view(2, 1, 1, D_MODEL).expand_as(h_ctx))
    with pytest.raises(AssertionError):
        step_states(x, torch.zeros(L * S, L))


def test_step_weight_is_a_parameter_that_starts_at_the_spline_and_draws_no_rng():
    """The learned map equals the B-spline at init and leaves every other init draw alone."""
    from model import T1DMAI
    from utils import forecast_step_weights, step_weight_departure

    torch.manual_seed(11)
    model = T1DMAI()
    after = torch.rand(1)
    assert isinstance(model.step_weight, torch.nn.Parameter) and model.step_weight.requires_grad
    assert torch.equal(model.step_weight.detach(), forecast_step_weights())
    drift, row_dev = step_weight_departure(model.step_weight)
    print(f"\n[DUMP] step_weight | init drift {drift:.3e}, row-sum dev {row_dev:.3e}")
    assert drift == 0.0 and row_dev < 1e-6

    torch.manual_seed(11)
    ref = T1DMAI()
    assert torch.equal(after, torch.rand(1)), "building the model consumed a different RNG stream"
    assert all(torch.equal(a, b) for a, b in zip(model.parameters(), ref.parameters()))


def test_step_weight_takes_gradient_and_moves_the_forecast(forecast_batch):
    """The loss reaches the map, and a changed map changes the median."""
    from model import T1DMAI

    torch.manual_seed(12)
    model = T1DMAI()
    patches, attn, anchor_bg = forecast_batch
    _q, median = model(patches, attn, anchor_bg)
    median.pow(2).sum().backward()
    g = model.step_weight.grad
    assert g is not None and torch.isfinite(g).all() and float(g.abs().max()) > 0.0

    with torch.no_grad():
        _q0, m0 = model(patches, attn, anchor_bg)
        model.step_weight.zero_()
        model.step_weight[:, 0] = 1.0
        _q1, m1 = model(patches, attn, anchor_bg)
    gap = float((m1 - m0).abs().max())
    print(f"\n[DUMP] step_weight | grad max {float(g.abs().max()):.3e}, median moved {gap:.3e}")
    assert gap > 0.0
    # Every step now reads the last context patch alone, so the median is flat over the horizon.
    assert torch.allclose(m1, m1[:, :1, :1].expand_as(m1), atol=1e-5)


def test_step_weight_sits_in_its_own_undecayed_adamw_group():
    """Muon would orthogonalise the map and weight decay would pull it off the spline."""
    from model import T1DMAI
    from risk_loss import KendallGalWeighting
    from train import _build_optimizers

    model = T1DMAI()
    muon_opt, adam_opt = _build_optimizers(model, KendallGalWeighting(), 0.02, 3e-4, 0.95)
    in_muon = any(p is model.step_weight for g in muon_opt.param_groups for p in g['params'])
    groups = [g for g in adam_opt.param_groups
              if any(p is model.step_weight for p in g['params'])]
    assert not in_muon
    assert len(groups) == 1 and len(groups[0]['params']) == 1
    assert groups[0]['weight_decay'] == 0.0


def test_seam_step_and_slope_change_track_the_interior(scaled_model, forecast_batch):
    """Across the patch edges the mean |median step| and mean |slope change| sit within
    [0.5, 2.0]x their interior means."""
    patches, attn, anchor_bg = forecast_batch
    with torch.no_grad():
        _q, median = scaled_model(patches, attn, anchor_bg)

    r_step, r_curv = _seam_ratios(median.reshape(ROWS, L * S))
    print(f"\n[DUMP] seam/interior | step {r_step:.3f} slope change {r_curv:.3f}")
    assert 0.5 <= r_step <= 2.0, f"seam/interior step ratio {r_step:.3f}"
    assert 0.5 <= r_curv <= 2.0, f"seam/interior slope-change ratio {r_curv:.3f}"


def test_a_per_patch_constant_decode_fails_that_band(scaled_model, forecast_batch):
    """The band is not vacuous: hold one state flat across each patch's steps — the
    superseded per-patch decode — and every step change lands on the patch edges."""
    from utils import assemble_quantiles

    patches, attn, anchor_bg = forecast_batch
    cap: dict[str, torch.Tensor] = {}
    handle = scaled_model.final_norm.register_forward_hook(
        lambda _m, _i, out: cap.__setitem__('x', out))
    try:
        with torch.no_grad():
            scaled_model(patches, attn, anchor_bg)
    finally:
        handle.remove()

    node = cap['x'][:, -L:]
    B = node.shape[0]
    with torch.no_grad():
        head_raw = scaled_model.bg_head(node.unsqueeze(2).expand(B, L, S, D_MODEL))
        _q, median = assemble_quantiles(
            head_raw, anchor_bg, tie_beta=scaled_model.spread_tie_beta)
    r_step, r_curv = _seam_ratios(median.reshape(ROWS, L * S))
    print(f"\n[DUMP] per-patch-constant control | step {r_step:.3g} slope change {r_curv:.3g}")

    assert r_step > 2.0 and r_curv > 2.0


def test_init_median_is_the_anchor_at_every_step():
    """At BG_HEAD_INIT_SCALE the head's output is near zero, so the median sits on
    f(anchor_bg) — the forecast starts at persistence."""
    from model import T1DMAI
    from utils import kovatchev_f

    torch.manual_seed(0)
    m = T1DMAI().eval()
    patches, attn, anchor_bg = right_edge_inputs(ROWS, n_ctx=N_CTX, seed=1)
    with torch.no_grad():
        _q, median = m(patches, attn, anchor_bg)
    dev = float((median - kovatchev_f(anchor_bg).view(-1, 1, 1)).abs().max())
    print(f"\n[DUMP] init | max|median - f(anchor_bg)| over every step = {dev:.4f}")

    assert dev < 0.05


def test_median_is_the_middle_quantile_and_the_fan_ascends(scaled_model, forecast_batch):
    patches, attn, anchor_bg = forecast_batch
    with torch.no_grad():
        q_tau, median = scaled_model(patches, attn, anchor_bg)
    k = QUANTILE_LEVELS.index(0.5)
    diffs = q_tau[..., 1:] - q_tau[..., :-1]
    print(f"\n[DUMP] fan | median == q_tau[..., {k}], min adjacent gap "
          f"{float(diffs.min()):.3e}")

    assert torch.equal(median, q_tau[..., k])
    assert (diffs > 0).all()

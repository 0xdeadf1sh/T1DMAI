"""Synthetic CGM gaps: the training sampler, the fixed eval scenarios, and the patch write."""

import numpy as np
import pytest
import torch

from config import N_INPUT_FEATURES, PREDICTION_PATCHES

GAP_SEED = 20261208


def _get_stats():
    import os
    from normalization import (compute_normalization_stats,
                               load_normalization_stats, NORM_STATS_FILE)
    if os.path.exists(NORM_STATS_FILE):
        return load_normalization_stats()
    return compute_normalization_stats(master_seed=42, n_patients=4)


@pytest.mark.parametrize('n_ctx', [48, 49, 200, 336])
def test_sampler_never_touches_the_anchor_patch(n_ctx):
    from data import sample_gap_patches
    gapped = 0
    for i in range(2000):
        g = sample_gap_patches(n_ctx, np.random.default_rng((GAP_SEED, i)))
        if not len(g):
            continue
        gapped += 1
        assert g.dtype == np.int64
        assert np.array_equal(g, np.unique(g))
        assert g.min() >= 0 and g.max() <= n_ctx - 2, (n_ctx, g.min(), g.max())
    print(f'DUMP n_ctx={n_ctx} gapped_share={gapped / 2000:.3f}')
    assert 0.25 < gapped / 2000 < 0.35


def test_sampler_reaches_a_full_day_and_the_anchor_neighbourhood():
    from data import sample_gap_patches
    longest, near = 0, 0
    for i in range(4000):
        g = sample_gap_patches(336, np.random.default_rng((GAP_SEED, i)))
        if len(g):
            longest = max(longest, len(g))
            near += int(g.max() == 336 - 2)
    print(f'DUMP longest={longest} ends_at_anchor_neighbour={near}')
    assert longest >= 48
    assert near > 0


def test_sampler_off_at_zero_probability(monkeypatch):
    import config
    from data import sample_gap_patches
    monkeypatch.setattr(config, 'AUG_GAP_PROB', 0.0)
    assert not any(len(sample_gap_patches(200, np.random.default_rng(i))) for i in range(200))


def test_scenarios_pin_their_spans():
    from data import scenario_gap_patches
    assert len(scenario_gap_patches('none', 100)) == 0
    assert np.array_equal(scenario_gap_patches('near24h', 100), np.arange(50, 98))
    assert np.array_equal(scenario_gap_patches('far24h', 100), np.arange(28, 76))
    assert np.array_equal(scenario_gap_patches('far6h', 100), np.arange(64, 76))
    # Overruns the left edge at the minimum context: clipped, never shifted.
    assert np.array_equal(scenario_gap_patches('far24h', 48), np.arange(0, 24))


def _build(stats, gaps, blind):
    from data import _build_sample, row_trajectory, simulate_row
    row, icr = simulate_row(GAP_SEED)
    return _build_sample(
        data=row_trajectory(row, 0), icr=icr, stats=stats,
        rng=np.random.default_rng(GAP_SEED ^ 0xDEADBEEF), blind=blind, boundary=True,
        context_gaps=gaps)


@pytest.mark.parametrize('blind', [False, True])
def test_a_gap_withholds_bg_and_keeps_logged_doses(blind):
    """Only feat 0 and the bit move; a gap's doses stay as logged even under blind."""
    from data import BG_MASKED_FEAT, _pad_and_mask, scenario_gap_patches
    stats = _get_stats()
    plain = _build(stats, None, blind)
    gapped = _build(stats, lambda n: scenario_gap_patches('near24h', n), blind)
    n_ctx = plain['n_context_patches']
    assert gapped['n_context_patches'] == n_ctx
    gaps = torch.from_numpy(scenario_gap_patches('near24h', n_ctx))

    p, g = plain['patches'], gapped['patches']
    bit = g[:, BG_MASKED_FEAT::N_INPUT_FEATURES][:, 0] > 0.5
    want = torch.zeros(len(bit), dtype=torch.bool)
    want[gaps] = True
    want[n_ctx:] = True
    assert torch.equal(bit, want)
    assert bool((g[gaps, 0::N_INPUT_FEATURES] == 0.0).all())
    for f in range(1, BG_MASKED_FEAT):
        assert torch.equal(g[:, f::N_INPUT_FEATURES], p[:, f::N_INPUT_FEATURES]), f
    keep = torch.ones(len(bit), dtype=torch.bool)
    keep[gaps] = False
    assert torch.equal(g[keep], p[keep])
    assert torch.equal(gapped['targets'], plain['targets'])
    assert gapped['bg_formula_data']['last_bg'] == plain['bg_formula_data']['last_bg']

    _, attn = _pad_and_mask([g], [0], len(g), torch.zeros(1, len(g), dtype=torch.bool))
    visible = ~bit
    assert not bool(attn[0][visible][:, gaps].any()), 'a visible row reads a gap'
    assert bool(visible[n_ctx - 1]) and int(bit[-PREDICTION_PATCHES:].sum()) == PREDICTION_PATCHES


def test_mask_context_gaps_refuses_the_anchor_patch():
    from config import PATCH_DIM
    from data import mask_context_gaps
    with pytest.raises(AssertionError):
        mask_context_gaps(torch.zeros(60, PATCH_DIM), 50, np.array([49], dtype=np.int64))


def test_scenario_is_refused_on_the_training_slab():
    from data import PolyphemusDataset
    stats = _get_stats()
    with pytest.raises(ValueError):
        PolyphemusDataset(0, 1, 1, stats, gap_scenario='near24h')
    with pytest.raises(ValueError):
        PolyphemusDataset(0, 1, 1, stats, cache_partition='val', gap_scenario='nope')

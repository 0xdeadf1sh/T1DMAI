"""``train.py`` under the blind policy (``config.BLIND`` / ``--blind``).

Pins: the validation batch is blind on the horizon only; the counterfactual section
renders only when the probe ran; a resume refuses the other policy.
"""

import pytest
import torch

from config import (
    ARCH_VERSION, INPUT_LAYOUT, MASKABLE_FEATS, N_INPUT_FEATURES, PATCH_SIZE,
    PREDICTION_PATCHES,
)
from data import T1DMDataset, collate_fn, zero_dose_fill, masked_channel_policy
from normalization import load_normalization_stats

import train

N_SAMPLES = 4
SEED = 20_260_815


@pytest.fixture(scope='module')
def stats():
    return load_normalization_stats()


@pytest.fixture(scope='module')
def blind_batch(stats):
    """What the fork's validation sees."""
    ds = T1DMDataset(master_seed=SEED, total_steps=N_SAMPLES, batch_size=1,
                     normalization_stats=stats, patient_uniform_sample_prob=0.0,
                     blind=True)
    return collate_fn([ds[i] for i in range(N_SAMPLES)])


def _dose_cells(patches: torch.Tensor, rows, cols) -> dict[int, torch.Tensor]:
    """``{feat: (n, len(cols), PATCH_SIZE)}`` for the three dose channels."""
    return {f: patches[rows][:, cols, f::N_INPUT_FEATURES] for f in MASKABLE_FEATS}


def test_the_validation_batch_is_blind_on_the_horizon_and_only_there(blind_batch, stats):
    """Validation forwards the dataset's own sample, so the dataset must blind the horizon.

    Withhold only bg and the clinical suite measures a conditioned forecast this model
    never trains on; blind the context too and the evidence is destroyed.
    """
    fill = zero_dose_fill(stats)
    plain_ds = T1DMDataset(master_seed=SEED, total_steps=N_SAMPLES, batch_size=1,
                           normalization_stats=stats, patient_uniform_sample_prob=0.0)
    plain = collate_fn([plain_ds[i] for i in range(N_SAMPLES)])
    T = blind_batch['patches'].shape[1]
    assert plain['patches'].shape[1] == T, "the blind flag moved a window width"
    zone = list(range(T - PREDICTION_PATCHES, T))
    rows = torch.arange(N_SAMPLES)

    moved = False
    for feat, cells in _dose_cells(blind_batch['patches'], rows, zone).items():
        assert cells.shape[-1] == PATCH_SIZE
        expected = torch.full_like(cells, float(fill[feat]))
        assert torch.equal(cells, expected), (
            f"feat {feat} on the horizon is not the fill: max|delta| "
            f"{float((cells - expected).abs().max()):.6g}")
        moved |= not torch.equal(plain['patches'][:, zone, feat::N_INPUT_FEATURES], cells)
    assert moved, (
        "the announced dataset built the same tensor — this batch announces no "
        "dose on its horizon, so the assertions above have no subject")

    ctx = list(range(T - PREDICTION_PATCHES))
    assert torch.equal(blind_batch['patches'][:, ctx], plain['patches'][:, ctx]), (
        "the blind flag changed a patch outside the horizon")
    assert torch.equal(blind_batch['attn_mask'], plain['attn_mask'])
    assert torch.equal(blind_batch['targets'], plain['targets'])
    print(f"\n[DUMP] blind validation batch: T={T}, horizon {zone[0]}..{zone[-1]} at the "
          f"fill, {len(ctx)} context patches identical to the announced build")


def test_the_counterfactual_section_renders_only_when_the_probe_ran():
    """A blind model reads a perturbed dose as constant, so cf_insulin_sign would sit at
    chance — the signature of a model that stopped responding to insulin. The probe is
    skipped under blind, and its section must vanish rather than render as blanks.
    """
    synthetic = {'cf_n': 96, 'cf_carb_sign': 0.94, 'cf_insulin_sign': 0.88,
                 'cf_insulin_monotonic': 0.71,
                 'cf_carb_monotonic': 0.8, 'cf_carb_gain': 0.7, 'cf_insulin_gain': 0.6,
                 'cf_carb_linearity': 1.9,
                 'cf_insulin_linearity': 1.7, 'cf_insulin_linearity_ref': 1.8,
                 'cf_insulin_preaction_dbg': 0.3, 'cf_carb_onset_frac': 1.0,
                 'cf_insulin_onset_frac': 0.9, 'cf_carb_onset_lag_min': 5.0,
                 'cf_insulin_onset_lag_min': -5.0, 'cf_meal_coverage': 0.7,
                 'cf_meal_coverage_ref': 0.8}
    probed = train._render_validation_table(1, dict(synthetic))
    skipped = train._render_validation_table(1, {})
    for label in ('Counterfactual', 'carb sign', 'insulin sign',
                  'insulin monotonic', 'insulin gain', 'insulin pre-action',
                  'matched-bolus coverage'):
        assert label in probed, f"the table does not render {label!r} — no subject"
        assert label not in skipped, f"the table renders {label!r} with no probe run"
    print("\n[DUMP] counterfactual section: rendered with cf_n, absent without")


def _resume_ckpt(blind: bool) -> dict:
    """The fields ``_check_resume_architecture`` reads up to and including the policy."""
    return {'arch_version': ARCH_VERSION, 'input_layout': INPUT_LAYOUT,
            'training_config': {'masked_channel_policy': masked_channel_policy(blind=blind)}}


def test_a_resume_refuses_the_other_policy():
    """Weights trained under one policy, resumed under the other, train a model whose
    stamp names neither."""
    for stored, run in ((True, False), (False, True)):
        with pytest.raises(SystemExit) as exc:
            train._check_resume_architecture(_resume_ckpt(stored), 'x.pt', blind=run)
        msg = str(exc.value)
        assert 'masked_channel_policy' in msg, msg
        print(f"\n[DUMP] stored blind={stored}, run blind={run}: {msg}")


def test_the_conformal_fit_refuses_a_policy_it_was_not_asked_for():
    """The flag and the checkpoint's stamp must agree, both ways.

    This is the delta that SHIPS: fitted under the wrong policy it is a wrong interval
    on the phone, not a wrong figure on a page, and nothing downstream can tell.
    """
    import calibrate_conformal as C

    blind_ck = {'training_config': {'masked_channel_policy':
                                    masked_channel_policy(blind=True)}}
    plain_ck = {'training_config': {'masked_channel_policy':
                                    masked_channel_policy(blind=False)}}
    assert C._check_policy(blind_ck, blind=True) == masked_channel_policy(blind=True)
    assert C._check_policy(plain_ck, blind=False) == masked_channel_policy(blind=False)
    assert C._check_policy({}, blind=False) == masked_channel_policy(blind=False)
    for ck, blind in ((blind_ck, False), (plain_ck, True), ({}, True)):
        with pytest.raises(SystemExit):
            C._check_policy(ck, blind=blind)


def _guard_module():
    """``calibrate_conformal.py`` holds the policy guard."""
    import calibrate_conformal
    return calibrate_conformal


def _ckpt(policy) -> dict:
    """A checkpoint's ``training_config``, with or without the policy key."""
    tc = {}
    if policy is not None:
        tc['masked_channel_policy'] = policy
    return {'training_config': tc}


def test_a_blind_checkpoint_is_refused_by_a_conditioned_fit():
    """The shipping direction: a blind ``train.py`` run writes 'blind', and a fit without
    ``--blind`` announces doses on the span it predicts."""
    F = _guard_module()
    with pytest.raises(SystemExit) as exc:
        F._check_policy(_ckpt(masked_channel_policy(blind=True)), blind=False)
    msg = str(exc.value)
    print(f"\n[DUMP] refusal:\n{msg}")
    assert 'blind' in msg and 'announced' in msg, (
        "the refusal names neither policy — the operator cannot act on it")


def test_a_conditioned_checkpoint_is_refused_by_a_blind_fit():
    """An equality, not a one-sided blacklist: "refuse 'blind'" passes every test above
    and ships a blind-fitted band on a conditioned checkpoint."""
    F = _guard_module()
    for stored in (masked_channel_policy(blind=False), None):
        with pytest.raises(SystemExit):
            F._check_policy(_ckpt(stored), blind=True)


def test_an_unstamped_checkpoint_reads_as_announced():
    """Absence is information, not ignorance: a blind run always stamps the key, so an
    unstamped checkpoint was trained announced — as every checkpoint on disk was."""
    F = _guard_module()
    assert F._check_policy(_ckpt(None), blind=False) == masked_channel_policy(blind=False)
    assert F._check_policy({}, blind=False) == masked_channel_policy(blind=False)

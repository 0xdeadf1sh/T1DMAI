"""Regressions for defects found in review: leaks, silent mismatches and layout refusals."""
from __future__ import annotations

import argparse

import numpy as np
import pytest
import torch


class _FakeCache:
    def __init__(self, bg: np.ndarray) -> None:
        self.bg = bg
        self.subjects = {0: {"n": len(bg), "t0": 0}}

    def channels(self, rec: dict, lo: int, hi: int) -> dict[str, np.ndarray]:
        return {"bg": self.bg[lo:hi]}


def test_submission_plan_refuses_an_anchor_gap_bridged_from_the_zone():
    """A NaN at the row's own reading must not be filled from the first forecast step."""
    from export_submission import _plan
    from config import PATCH_SIZE

    n = 40 * PATCH_SIZE
    bg = np.full(n, 110.0, dtype=np.float32)
    row = 20 * PATCH_SIZE          # the row's reading sits at index origin - 1 == row
    args = argparse.Namespace(max_interp_steps=3, max_context=10)
    t = np.array([row * 300], dtype=np.int64)

    kept = _plan(_FakeCache(bg), {0: [0]}, t, args, PATCH_SIZE)
    assert len(kept["row"]) == 1 and int(kept["origin"][0]) == row + 1

    gap = bg.copy()
    gap[row] = np.nan
    dropped = _plan(_FakeCache(gap), {0: [0]}, t, args, PATCH_SIZE)
    print(f"\n[DUMP] submission plan | clean {len(kept['row'])} row, anchor gap "
          f"{len(dropped['row'])} rows")
    assert len(dropped["row"]) == 0, "a row whose own reading is missing was anchored"

    inner = bg.copy()
    inner[row - 2] = np.nan        # bracketed by context readings on both sides
    assert len(_plan(_FakeCache(inner), {0: [0]}, t, args, PATCH_SIZE)["row"]) == 1


def test_conformal_delta_cannot_push_a_band_past_the_physical_range():
    """An edge at the rail plus a positive delta stays inside [BG_CLAMP_MIN, BG_CLAMP_MAX]."""
    from inference import _apply_conformal
    from config import PREDICTION_PATCHES, PATCH_SIZE, N_QUANTILES, QUANTILE_LEVELS
    from T1DMSIM.simulator import BG_CLAMP_MIN, BG_CLAMP_MAX

    med = QUANTILE_LEVELS.index(0.5)
    ramp = torch.linspace(-150.0, 150.0, N_QUANTILES)
    bands = (250.0 + ramp).expand(PREDICTION_PATCHES, PATCH_SIZE, N_QUANTILES).clone()
    delta = np.zeros((PREDICTION_PATCHES * PATCH_SIZE, N_QUANTILES), dtype=np.float32)
    delta[:, -1], delta[:, 0] = 30.0, -200.0
    out = _apply_conformal(bands, delta)
    print(f"\n[DUMP] conformal clamp | lo {float(out.min()):.1f} hi {float(out.max()):.1f}")
    assert float(out.max()) <= BG_CLAMP_MAX and float(out.min()) >= BG_CLAMP_MIN
    assert torch.equal(out[..., med], bands[..., med])
    assert bool((out[..., 1:] >= out[..., :-1]).all())


def test_eval_checkpoint_check_refuses_layout_context_and_policy_mismatches():
    """One helper guards every evaluation loader; each mismatch exits naming itself."""
    import config
    from data import MASKED_CHANNEL_POLICY_BLIND, check_eval_checkpoint

    good = {"input_layout": config.INPUT_LAYOUT,
            "training_config": {"max_context_patches": config.MAX_CONTEXT_PATCHES}}
    check_eval_checkpoint(good, "ok.pt")
    check_eval_checkpoint({}, "unstamped.pt") if config.INPUT_LAYOUT == "curves" else None

    other = next(k for k in config.INPUT_LAYOUTS if k != config.INPUT_LAYOUT)
    with pytest.raises(SystemExit, match="input layout"):
        check_eval_checkpoint({**good, "input_layout": other}, "layout.pt")
    with pytest.raises(SystemExit, match="max_context_patches"):
        check_eval_checkpoint(
            {**good, "training_config": {"max_context_patches": 7}}, "ctx.pt")
    blind = {**good, "training_config": {**good["training_config"],
                                         "masked_channel_policy": MASKED_CHANNEL_POLICY_BLIND}}
    with pytest.raises(SystemExit, match="masked_channel_policy"):
        check_eval_checkpoint(blind, "blind.pt")
    check_eval_checkpoint(blind, "blind.pt", announces=False)


def test_every_evaluation_loader_refuses_a_blind_checkpoint(tmp_path):
    """day_curves and the README figure loader share report.load_model's refusal."""
    import sys
    import os
    import config
    from data import MASKED_CHANNEL_POLICY_BLIND
    from model import T1DMAI
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for sub in ("metrics", os.path.join("metrics", "sim")):
        sys.path.insert(0, os.path.join(root, sub))
    import day_curves
    import make_readme_figures
    from metrics.core import report

    path = str(tmp_path / "blind.pt")
    torch.save({"model_state_dict": T1DMAI().state_dict(),
                "input_layout": config.INPUT_LAYOUT,
                "training_config": {"masked_channel_policy": MASKED_CHANNEL_POLICY_BLIND}},
               path)
    cpu = torch.device("cpu")
    for name, load in (("report", lambda: report.load_model(cpu, path)),
                       ("day_curves", lambda: day_curves.load_model(cpu, path)),
                       ("readme", lambda: make_readme_figures._load_model(path, cpu))):
        with pytest.raises(SystemExit, match="masked_channel_policy"):
            load()
        print(f"[DUMP] blind refusal | {name} refused")


def test_finetune_blind_flag_defaults_to_config():
    """An omitted --blind must leave the policy to config.BLIND, not force the blind one."""
    import finetune
    import sys

    argv = sys.argv
    sys.argv = ["finetune.py", "--cache", "x"]
    try:
        args = finetune.parse_args()
    finally:
        sys.argv = argv
    assert args.blind is None, f"--blind default is {args.blind!r}, not deferred to config"


def test_checkpoint_loss_knobs_are_read_back(monkeypatch):
    """validate and finetune score under the checkpoint's D slot; resume refuses another."""
    import config
    import finetune
    import train
    from model import T1DMAI

    for k in ("MEDIAN_LOSS", "MSE_ALPHA", "CURVATURE_LAMBDA", "INPUT_LAYOUT"):
        monkeypatch.setattr(config, k, getattr(config, k))
    monkeypatch.setenv(config.INPUT_LAYOUT_ENV, config.INPUT_LAYOUT)
    ckpt = {"model_state_dict": T1DMAI().state_dict(), "arch_version": config.ARCH_VERSION,
            "input_layout": config.INPUT_LAYOUT,
            "training_config": {"median_loss": "dts", "mse_alpha": 0.25,
                                "curvature_lambda": 0.5}}
    with pytest.raises(SystemExit, match="median_loss"):
        train._check_resume_architecture(
            {**ckpt, "training_config": {"median_loss": "dts"}}, "dts.pt")
    finetune._apply_checkpoint_dims(ckpt)
    got = (config.MEDIAN_LOSS, config.MSE_ALPHA, config.CURVATURE_LAMBDA)
    print(f"\n[DUMP] loss knobs | config now {got}")
    assert got == ("dts", 0.25, 0.5)


class _Subjects:
    def __init__(self, subjects: list[dict]) -> None:
        self.subjects = subjects

    def train_len(self, rec: dict) -> int:
        ts = int(rec["test_start"])
        return int(rec["n"]) if ts < 0 else min(int(rec["n"]), ts)


def test_val_days_cut_is_absolute_across_a_phone_archive_sensor_subjects():
    """No sibling record of one archive may train on a step another holds out."""
    import copy
    import finetune
    from finetune_data import STEP_S

    day = 288
    recs = [
        {"pool": "phone", "source": "a", "sid": "p", "t0": 0, "n": 60 * day, "test_start": -1},
        {"pool": "phone", "source": "a", "sid": "p-s1", "t0": 0, "n": 30 * day,
         "test_start": -1},
        {"pool": "phone", "source": "a", "sid": "p-s2", "t0": 50 * day * STEP_S,
         "n": 10 * day, "test_start": -1},
        {"pool": "metabonet", "source": "m", "sid": "x", "t0": 0, "n": 60 * day,
         "test_start": -1},
    ]
    train, ev = _Subjects(copy.deepcopy(recs)), _Subjects(copy.deepcopy(recs))
    finetune._hold_out_validation(train, ev, 7 * day)

    val = [(r["pool"], r["source"], r["t0"] + r["val_lo"] * STEP_S,
            r["t0"] + r["val_hi"] * STEP_S) for r in ev.subjects]
    assert len(val) == 2, "a sensor subject ending before the cut gives up no validation span"
    for r in train.subjects:
        lo, hi = r["t0"], r["t0"] + train.train_len(r) * STEP_S
        for pool, source, a, b in val:
            if (pool, source) == (r["pool"], r["source"]):
                overlap = min(hi, b) - max(lo, a)
                assert overlap <= 0, f"{r['sid']} trains on {overlap / STEP_S / day:.2f} d of val"
    by_sid = {r["sid"]: train.train_len(r) for r in train.subjects}
    print(f"\n[DUMP] val-days cut | trainable days "
          f"{ {k: round(v / day, 1) for k, v in by_sid.items()} }")
    assert by_sid == {"p": 53 * day, "p-s1": 30 * day, "p-s2": 3 * day, "x": 53 * day}


def test_carb_augmentation_moves_a_point_dose_with_its_descriptors(monkeypatch):
    """Under events the grams are scaled and every carb channel shifts by the same lag."""
    import config
    import data

    monkeypatch.setattr(data, "INPUT_LAYOUT", "events")
    monkeypatch.setattr(config, "AUG_CARB_SCALE_SD", 0.3)
    monkeypatch.setattr(config, "AUG_CARB_SHIFT_MAX", 4)
    n = 64
    traj = {"bg_observed": np.full(n, 120.0, dtype=np.float32)}
    for c in data.CARB_EVENT_CHANNELS:
        traj[c] = np.zeros(n, dtype=np.float32)
        traj[c][30] = 40.0 if c == "carb_g" else 0.5
    moved = set()
    for seed in range(12):
        out = data.augment_trajectory(traj, np.random.default_rng(seed))
        at = {c: int(np.flatnonzero(out[c])[0]) for c in data.CARB_EVENT_CHANNELS}
        assert len(set(at.values())) == 1, f"dose and descriptors split: {at}"
        moved.add(at["carb_g"] - 30)
        for c in data.CARB_EVENT_CHANNELS[1:]:
            assert float(out[c].sum()) == pytest.approx(0.5)
    print(f"\n[DUMP] events carb aug | lags seen {sorted(moved)}")
    assert len(moved) > 1 and max(abs(k) for k in moved) <= 4

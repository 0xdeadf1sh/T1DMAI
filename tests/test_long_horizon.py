"""The two-slice validation path, run under an 8 h config in a fresh interpreter."""
import json
import os
import subprocess
import sys

import numpy as np

import train

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_SCRIPT = r'''
import json, pathlib, sys, types
path = pathlib.Path("config.py")
src = path.read_text()
assert "PREDICTION_HORIZON_HOURS = 2\n" in src
mod = types.ModuleType("config")
mod.__file__ = str(path.resolve())
sys.modules["config"] = mod
exec(compile(src.replace("PREDICTION_HORIZON_HOURS = 2\n", "PREDICTION_HORIZON_HOURS = 8\n"),
             str(path), "exec"), mod.__dict__)
import torch
import train
from data import PolyphemusDataset
from model import Polyphemus
from normalization import load_normalization_stats
from risk_loss import KendallGalWeighting
n = 8
train.VALIDATION_N_PATIENTS = n
stats = load_normalization_stats()
dev = torch.device("cpu")
m = train._run_validation(
    Polyphemus().to(dev), PolyphemusDataset(master_seed=20_000_017, total_steps=n, batch_size=1,
                                  normalization_stats=stats, patient_uniform_sample_prob=0.0),
    stats, dev, KendallGalWeighting().to(dev))
cols = [c for c, _ in train._val_log_columns()]
print(json.dumps({
    "long": train.LONG_VALIDATION, "suffix": train.LONG_SUFFIX,
    "sel": train.full_horizon_key("val_loss_total"),
    "cols": cols, "keys": sorted(m), "table": train._strip_ansi(
        train._render_validation_table(1, m, None)),
}))
'''


def test_an_8h_config_writes_every_declared_column_and_selects_on_8h():
    out = subprocess.run([sys.executable, '-c', _SCRIPT], cwd=ROOT, capture_output=True,
                         text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-4000:]
    r = json.loads(out.stdout.strip().splitlines()[-1])
    assert r['long'] and r['suffix'] == '_8h' and r['sel'] == 'val_loss_total_8h'
    assert len(r['cols']) == len(set(r['cols']))
    caller = {'step', 'train_loss_ema', 'overfit_ratio'}
    missing = [c for c in r['cols'] if c not in r['keys'] and c not in caller
               and not c.startswith('conf_')]
    assert not missing, missing
    assert 'val_loss_total_8h' in r['cols'] and 'bg_rmse_480' in r['cols']
    loss = next(ln for ln in r['table'].splitlines() if 'val_loss_total' in ln)
    assert ' / ' in loss and '—' not in loss.split('│')[2], loss


def test_a_long_run_shows_the_roughness_reference_in_the_label(monkeypatch):
    doc = {'figures': {'median_roughness': {'value': 0.008001},
                       'median_roughness_far': {'value': 0.005175}}}
    monkeypatch.setattr(train, 'LONG_VALIDATION', True)
    monkeypatch.setattr(train, 'LONG_SUFFIX', '_8h')
    monkeypatch.setattr(train.sim_dose_reference, 'load_reference', lambda *a, **k: doc)
    page = train._strip_ansi(train._render_validation_table(
        1, {'median_roughness': 1e-5, 'median_roughness_far': 2e-5}, None))
    assert 'median_roughness (ref <0.008001 @8h)' in page, page
    assert 'far (last patch) (ref <0.005175 @8h)' in page, page


def test_per_d_false_alarms_use_the_per_d_exposure():
    rng = np.random.default_rng(0)
    n_win, p, s = 40, 4, train.PATCH_SIZE
    k = len(train.QUANTILE_LEVELS)
    base = rng.uniform(60, 140, (n_win * p, s, 1))
    q = np.sort(np.clip(base + rng.normal(0, 25, (n_win * p, s, k)), 20, 400), axis=-1)
    true = np.clip(base[..., 0] + rng.normal(0, 20, (n_win * p, s)), 20, 400)
    d = np.tile(np.arange(1, p + 1), n_win)
    g = np.repeat(np.arange(n_win), p)
    a = train._forecast_fan_columns(q, true, d, g, 10.0, n_patches=p)
    b = train._forecast_fan_columns(q, true, d, g, 10.0, n_patches=p, per_d_observed_days=2.5)
    per_d = [key for key in a if key.startswith('alarm_hypo_fa_day@') and key.count('@') == 2]
    pooled = [key for key in a if key.startswith('alarm_hypo_fa_day@') and key.count('@') == 1]
    assert any(a[key] for key in per_d)
    for key in per_d:
        assert (a[key] is None and b[key] is None) or np.isclose(b[key], 4 * a[key]), key
    for key in pooled:
        assert a[key] == b[key], key

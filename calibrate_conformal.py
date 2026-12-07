"""Fit region-binned split-conformal quantile bands on the reserved partition; run after training.
Writes ckpt['conformal_delta'], the forecast band that ships.
Usage: python calibrate_conformal.py --checkpoint checkpoints/t1dmai_best.pt [--n-cal 64] [--blind]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "metrics/sim"))

import config
import conformal
import mondrian
from model import T1DMAI
from data import check_eval_checkpoint, masked_channel_policy, require_curves_layout
from inference import predict
from normalization import load_normalization_stats

H = config.PREDICTION_PATCHES * config.PATCH_SIZE
LEVELS = config.QUANTILE_LEVELS
MED = LEVELS.index(0.5)
LO, HI, H10 = LEVELS.index(0.05), LEVELS.index(0.95), LEVELS.index(0.10)

ANNOUNCE = (0, 1)                          # carb, insulin
CAL_RUN_MARGIN_HOURS = 48.0                # simulated past the first full window, per patient
# Checked: an announced set short of CHANNEL_TO_FEAT leaves that slot at normalize(0).
require_curves_layout('conformal calibration on simulated patients')
assert ANNOUNCE == tuple(config.CHANNEL_TO_FEAT), (
    f"announced set {ANNOUNCE} != announceable set {tuple(config.CHANNEL_TO_FEAT)}")


def _check_policy(ckpt: dict, blind: bool) -> str:
    """The checkpoint's masked-channel policy; SystemExit if it doesn't match this fit's.

    Wrong policy is wrong cal/test exchangeability, so a fit here ships a wrong band.
    An absent key reads as announced — the blind trainer always stamps it.
    """
    stored = str((ckpt.get('training_config') or {}).get(
        'masked_channel_policy', masked_channel_policy(blind=False)))
    wanted = masked_channel_policy(blind=blind)
    if stored != wanted:
        raise SystemExit(
            f"masked_channel_policy mismatch: the checkpoint was trained "
            f"{stored!r} and this fit would run {wanted!r}. The delta lands in "
            "ckpt['conformal_delta'] and every inference call handed it applies "
            "it, so a band fitted on the other regime would ship. "
            + ('Drop --blind.' if blind else 'Pass --blind.')
        )
    return stored


def _collect(model, seeds, stats, device, blind: bool = False) -> dict:
    """Run the forecast over fresh sim patients: q/true/peak/exc/patient (N,...).

    blind matches train.py's blind policy; must match the ckpt.
    """
    import sim_data as S
    from sim_data import build_sim_feature_stack, _smooth_sim_bg, _future_overrides
    from metrics.core.features import context_window
    from metrics.core.calibrate import CTX_STEPS, PRED_STEPS
    n_ctx = config.MAX_CONTEXT_PATCHES
    Q, T, J, E, P = [], [], [], [], []
    # A window needs CTX_STEPS behind it; the margin gives each patient several origins.
    steps_per_hour = config.PATCH_SIZE * config._PATCHES_PER_HOUR
    hours = (CTX_STEPS + PRED_STEPS) / steps_per_hour + CAL_RUN_MARGIN_HOURS
    for pid, d in S.make_sim_runs(seeds, hours):
        feats = build_sim_feature_stack(d, stats)
        cgm = _smooth_sim_bg(d['bg_observed'])
        n = (len(cgm) // config.PATCH_SIZE) * config.PATCH_SIZE
        for ps in range(CTX_STEPS, n - PRED_STEPS + 1, 4 * config.PATCH_SIZE):
            tr = cgm[ps:ps + H]
            lb = float(cgm[ps - 1])
            if len(tr) < H:
                continue
            ctx = context_window(feats, ps, n_ctx)
            # Blind: announce nothing, so every future dose slot stays at zero-RAW baseline.
            ov = None if blind else _future_overrides(feats, ps, ANNOUNCE)
            out = predict(model, ctx, normalization_stats=stats, device=device,
                          overrides=ov)
            Q.append(out['bands'].detach().cpu().numpy().reshape(H, config.N_QUANTILES))
            T.append(tr)
            J.append(int(np.argmax(np.abs(tr - lb))))
            E.append(tr.max() - tr.min() > 25)
            P.append(pid)
    assert Q, f"no calibration window fits a {hours:.0f} h run at CTX_STEPS={CTX_STEPS}"
    return {'q': np.asarray(Q), 'true': np.asarray(T), 'peak': np.asarray(J),
            'exc': np.asarray(E), 'patient': list(P)}


def _peak_coverage(q, true, j, exc):
    """Excursion-peak coverage, lower-edge escape, hypo-edge escape and MEAN WIDTH.

    The width travels with the coverage because the two are traded against each other: a
    correction that widens every interval raises coverage and says nothing on its own.
    """
    rows = [i for i in range(len(q)) if exc[i]]
    c90 = np.mean([q[i, j[i], LO] <= true[i, j[i]] <= q[i, j[i], HI] for i in rows])
    below = np.mean([true[i, j[i]] < q[i, j[i], LO] for i in rows])
    hypo = np.mean([true[i, j[i]] < q[i, j[i], H10] for i in rows])
    width = np.mean([q[i, j[i], HI] - q[i, j[i], LO] for i in rows])
    return float(c90), float(below), float(hypo), float(width)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--n-cal', type=int, default=512,
                    help="reserved-partition patients to fit on. The fitted band's OWN "
                         "coverage is a random variable in this: over 60 random splits, "
                         "test coverage has sd 0.036 at 64 (p5-p95 0.838-0.946), 0.020 "
                         "at 256, 0.015 at 512, 0.011 at 1024. At 64 the mondrian "
                         "low-BG bin also draws ~14 windows, under its own "
                         "min_n_own_fit of 39, and silently falls back to the marginal "
                         "delta")
    ap.add_argument('--no-write', action='store_true', help='report only; do not modify the checkpoint')
    ap.add_argument('--blind', action='store_true',
                    help="fit under the blind policy train.py trains with --blind: "
                         "nothing announced in the future zone. Must match the "
                         "checkpoint's masked_channel_policy — a mismatch is refused")
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    check_eval_checkpoint(ckpt, args.checkpoint, announces=False)
    model = T1DMAI().to(device)
    sd = ckpt['model_state_dict']
    ema = ckpt.get('model_ema_state_dict')
    model.load_state_dict({k: ema.get(k, v) for k, v in sd.items()} if ema else sd, strict=True)
    model.eval()
    stats = ckpt.get('normalization_stats') or load_normalization_stats()

    print(f"masked_channel_policy: {_check_policy(ckpt, args.blind)}")

    ms = config.MASTER_SEED
    cal_seeds = tuple(ms + config.CALIBRATION_RESERVE_SEED_OFFSET + i for i in range(args.n_cal))
    test_seeds = tuple(range(8000, 8012))   # disjoint test band (the sim eval seeds)
    print(f"fitting conformal on {args.n_cal} reserved patients; evaluating on {len(test_seeds)} test patients…")
    cal = _collect(model, cal_seeds, stats, device, blind=args.blind)
    test = _collect(model, test_seeds, stats, device, blind=args.blind)

    cal_bin = mondrian.region_bin(mondrian.forecast_destination(cal['q'], MED))
    test_bin = mondrian.region_bin(mondrian.forecast_destination(test['q'], MED))
    delta, marginal, meta = mondrian.fit_mondrian(
        cal['q'], cal['true'], cal_bin, LEVELS, MED,
        patients=cal['patient'], protocol='forecast', verbose=True)

    tq_marg = conformal.apply_quantile_conformal(test['q'], marginal, MED)
    tq_mond = mondrian.apply_mondrian(test['q'], delta, test_bin, MED)

    # All three arms measured in THIS run: kovatchev_f_inv clamp changed since any archive.
    r = _peak_coverage(test['q'], test['true'], test['peak'], test['exc'])
    m = _peak_coverage(tq_marg, test['true'], test['peak'], test['exc'])
    c = _peak_coverage(tq_mond, test['true'], test['peak'], test['exc'])
    n_exc = int(np.sum(test['exc']))
    n_exc_pat = len({p for p, e in zip(test['patient'], test['exc']) if e})
    print(f"\nexcursion-peak, n={n_exc} windows from {n_exc_pat} patients "
          f"(of {len(test['q'])} windows, {len(set(test['patient']))} patients)")
    print(f"  {'':<28}{'raw':>9}{'marginal':>10}{'binned':>9}   target")
    print(f"  {'90% coverage':<28}{r[0]:9.3f}{m[0]:10.3f}{c[0]:9.3f}    0.90")
    print(f"  {'mean 90% width (mg/dL)':<28}{r[3]:9.1f}{m[3]:10.1f}{c[3]:9.1f}      —")
    print(f"  {'truth below lower-05 edge':<28}{r[1]:9.3f}{m[1]:10.3f}{c[1]:9.3f}    0.05")
    print(f"  {'truth below tau=0.10 (hypo)':<28}{r[2]:9.3f}{m[2]:10.3f}{c[2]:9.3f}    0.10")

    fc_report = mondrian.bin_report(
        {'raw': test['q'], 'marginal': tq_marg, 'binned': tq_mond},
        test['true'], test_bin, LO, HI, patients=test['patient'],
        step_groups=mondrian.forecast_d_step_groups(config.PREDICTION_PATCHES,
                                                    config.PATCH_SIZE))
    mondrian.print_bin_report(fc_report, 0.90,
                              "forecast protocol, per region bin and per d")

    if not args.no_write:
        # torch tensor: weights_only=True torch.load can't unpickle a numpy delta.

        # conformal_delta is (n_bins, S, K); apply per bin, as mondrian.apply_mondrian does.
        assert meta['shipped'] is True and meta['protocol'] == 'forecast'
        ckpt['conformal_delta'] = torch.from_numpy(delta.astype(np.float32))
        ckpt['conformal_delta_marginal'] = torch.from_numpy(marginal.astype(np.float32))
        ckpt['conformal_meta'] = {**meta, 'n_cal_patients': args.n_cal,
                                  'space': 'mgdl', 'source': 'sim'}
        torch.save(ckpt, args.checkpoint)
        print(f"\n  stored conformal_delta {tuple(delta.shape)} (n_bins, S, K) in "
              f"{args.checkpoint}; marginal baseline under conformal_delta_marginal")


if __name__ == '__main__':
    main()

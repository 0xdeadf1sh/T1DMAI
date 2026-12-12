"""Hub model card for one zoo model: scores, figures and README.md on MetaboNet.
python -m tools.zoo_card MODEL --runs R --exported E --cache C --template T --truth Y --out DIR
Scores the shipped forecast (predict_on_device) and band (median + band_offsets_mgdl); given
arms zero a dose channel at the input, the causal track keeps past doses only."""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from config import (BG_HYPER_THRESHOLD, BG_HYPO_THRESHOLD, HYPER_ALARM_QUANTILE_TAU,
                    HYPO_ALARM_QUANTILE_TAU, METRIC_BAND_TAU_HI, METRIC_BAND_TAU_LO,
                    QUANTILE_LEVELS)
from finetune_data import HORIZON_MINUTES, HORIZON_STEPS
from polyphemus_sim.simulator import BG_CLAMP_MAX, BG_CLAMP_MIN
from tools.publish_hf import DISCLAIMER, DROID, METABONET, MODELS, SOURCE, SPEC

LO, HI = QUANTILE_LEVELS.index(METRIC_BAND_TAU_LO), QUANTILE_LEVELS.index(METRIC_BAND_TAU_HI)
HYPO_EDGE = QUANTILE_LEVELS.index(HYPO_ALARM_QUANTILE_TAU)
HYPER_EDGE = QUANTILE_LEVELS.index(HYPER_ALARM_QUANTILE_TAU)
OUTER = (0, len(QUANTILE_LEVELS) - 1)
# (key, label, causal, insulin, carbs, colour)
TRACKS = (('given', 'Insulin + carbs', False, True, True, 'C0'),
          ('insulin', 'Insulin only', False, True, False, 'C1'),
          ('carbs', 'Carbs only', False, False, True, 'C2'),
          ('none', 'No doses', False, False, False, 'C7'),
          ('causal', 'Past doses only', True, True, True, 'C3'))
GLUCOSE_ONLY = (('given', 'Glucose only', False, True, True, 'C0'),)
CG_REGIONS = ('hypo', 'eu', 'hyper')
ZONE_COLOURS = ('#2ca02c', '#bcbd22', '#ff7f0e', '#d62728', '#7f0000')


def load_model(key: str, runs: str, causal: bool):
    from zoo.registry import models
    m = models()[key]()
    m.causal = causal
    with np.load(os.path.join(runs, key + ('_causal' if causal else ''), 'params.npz')) as z:
        m.load({k: z[k] for k in z.files})
    return m


def mask(w, causal: bool, insulin: bool, carbs: bool):
    from zoo.windows import drop_zone_doses
    if causal:
        w = drop_zone_doses(w)
    if not insulin:
        w.insulin[:] = 0.0
    if not carbs:
        w.carb[:] = 0.0
    return w


def predict(model, cache, tpl, track) -> tuple[np.ndarray, np.ndarray]:
    """``(rows, horizons)`` mg/dL with unanchored rows ladder-filled, and the anchored mask."""
    from export_submission import _apply_ladder
    from zoo.windows import template_windows
    pred = np.full((tpl.n_rows, len(HORIZON_MINUTES)), np.nan)
    for s, rows in tpl.rows_by_subject.items():
        w = template_windows(cache, {s: rows}, tpl.t_epoch, model.ctx)
        if len(w):
            pred[w.row] = model.predict_on_device(mask(w, *track[2:5]))[:, list(HORIZON_STEPS)]
    anchored = np.isfinite(pred).all(axis=1)
    _apply_ladder(pred, cache, tpl.rows_by_subject, tpl.t_epoch)
    return np.clip(pred, BG_CLAMP_MIN, BG_CLAMP_MAX), anchored


def band(p: np.ndarray, off: np.ndarray, j: int) -> np.ndarray:
    return np.clip(p[:, None] + off[:, HORIZON_STEPS[j]][None, :], BG_CLAMP_MIN, BG_CLAMP_MAX)


def detect(t: np.ndarray, p: np.ndarray, thr: float, side: str) -> dict:
    from zoo.paper_metrics import _mcc
    te, pe = (t < thr, p < thr) if side == 'hypo' else (t > thr, p > thr)
    tp, fp = int((te & pe).sum()), int((~te & pe).sum())
    fn, tn = int((te & ~pe).sum()), int((~te & ~pe).sum())
    return {'sens': tp / (tp + fn) if tp + fn else None, 'ppv': tp / (tp + fp) if tp + fp else None,
            'mcc': _mcc(tp, fp, fn, tn), 'events': tp + fn}


def score(d: dict, i: int, off: np.ndarray) -> dict:
    """Per horizon: level metrics of the median and of the band projection, detection on the
    median and on the alarm edges, and the band's coverage."""
    from zoo.paper_metrics import point_metrics
    drop = ('hypo_', 'rmse_hypo', 'me_hypo')
    out = {}
    for j, h in enumerate(HORIZON_MINUTES):
        t, p, o = d['truth'][:, j], d['pred'][i, :, j], d['origin']
        q = band(p, off, j)
        proj = np.clip(t, q[:, LO], q[:, HI])
        ok = np.isfinite(t) & np.isfinite(o) & (t > 0)
        tt, pp, qq = t[ok], p[ok], q[ok]
        med = {k: v for k, v in point_metrics(t, p, o, h).items() if not k.startswith(drop)}
        bnd = {k: v for k, v in point_metrics(t, proj, o, h).items() if not k.startswith(drop)}
        med |= {'hypo': detect(tt, pp, BG_HYPO_THRESHOLD, 'hypo'),
                'hyper': detect(tt, pp, BG_HYPER_THRESHOLD, 'hyper')}
        bnd |= {'hypo': detect(tt, qq[:, HYPO_EDGE], BG_HYPO_THRESHOLD, 'hypo'),
                'hyper': detect(tt, qq[:, HYPER_EDGE], BG_HYPER_THRESHOLD, 'hyper')}
        lv = np.array(QUANTILE_LEVELS)
        diff = tt[:, None] - qq
        cov = {'inner': float(100 * ((tt >= qq[:, LO]) & (tt <= qq[:, HI])).mean()),
               'outer': float(100 * ((tt >= qq[:, OUTER[0]]) & (tt <= qq[:, OUTER[1]])).mean()),
               'inner_width': float((qq[:, HI] - qq[:, LO]).mean()),
               'outer_width': float((qq[:, OUTER[1]] - qq[:, OUTER[0]]).mean()),
               'pinball': float(np.maximum(lv * diff, (lv - 1) * diff).mean()),
               'below': (100 * (diff < 0).mean(axis=0)).tolist()}
        out[str(h)] = {'median': med, 'band': bnd, 'coverage': cov}
    return out


def pick_examples(d: dict, i: int, anchored: np.ndarray) -> list[tuple[str, int]]:
    """Two origins per case, at the 40th and 60th percentile of error, from different people."""
    t, o, p = d['truth'], d['origin'], d['pred'][i]
    ok = np.isfinite(t).all(axis=1) & np.isfinite(o) & anchored
    err = np.sqrt(np.mean((p - t) ** 2, axis=1))
    meal = d['meal'] if d['meal'] is not None else np.zeros(len(o), bool)
    cases = (('Falls into a low', ok & (o >= 80) & (np.nanmin(t, axis=1) < BG_HYPO_THRESHOLD)),
             ('Rise after a meal', ok & meal & (np.nanmax(t, axis=1) - o > 40)),
             ('Calm night', ok & (d['hour'] < 6) & (np.abs(t - o[:, None]).max(axis=1) < 15)))
    picks = []
    for label, sel in cases:
        idx = np.flatnonzero(sel)
        idx = idx[np.argsort(err[idx], kind='stable')]
        used: set = set()
        for f in (0.4, 0.6):
            for k in range(int(f * max(len(idx) - 1, 0)), len(idx)):
                if d['keys'][idx[k]] not in used:
                    picks.append((label, int(idx[k])))
                    used.add(d['keys'][idx[k]])
                    break
    return picks


def dense(model, cache, tpl, row: int, track) -> dict | None:
    from zoo.windows import template_windows
    s = next(s for s, rows in tpl.rows_by_subject.items() if row in rows)
    w = template_windows(cache, {s: [row]}, tpl.t_epoch, model.ctx)
    if not len(w):
        return None
    w = mask(w, *track[2:5])
    return {'median': model.predict_on_device(w)[0], 'insulin': w.insulin[0], 'carb': w.carb[0]}


def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8, 'axes.grid': True, 'grid.color': '#dddddd',
                         'axes.spines.top': False, 'axes.spines.right': False})
    return plt


def fig_grids(d, entries, offs, figdir, sample: int = 3000) -> list[str]:
    """Clarke and DTS scatter: rows median and band projection per entry, columns horizons."""
    from metrics.core.figures import _draw_clarke
    import dts_grid
    from zoo.paper_metrics import clarke_zones
    plt = _plt()
    rng = np.random.default_rng(0)
    names = []
    for grid in ('clarke', 'dts'):
        rows = [(i, lab, kind) for i, lab in entries for kind in ('median', 'band')]
        fig, axes = plt.subplots(len(rows), len(HORIZON_MINUTES), squeeze=False,
                                 figsize=(2.4 * len(HORIZON_MINUTES), 2.5 * len(rows)))
        for r, (i, lab, kind) in enumerate(rows):
            for j, h in enumerate(HORIZON_MINUTES):
                ax = axes[r][j]
                t, p = d['truth'][:, j], d['pred'][i, :, j]
                if kind == 'band':
                    q = band(p, offs[i], j)
                    p = np.clip(t, q[:, LO], q[:, HI])
                ok = np.flatnonzero(np.isfinite(t) & np.isfinite(p) & (t > 0))
                s = rng.choice(ok, min(sample, len(ok)), replace=False)
                tt, pp = t[s], p[s]
                z = (clarke_zones(tt, pp) if grid == 'clarke'
                     else dts_grid.dts_zones(np.clip(tt, 40.0, None), pp))
                ax.scatter(tt, pp, s=2, c=[ZONE_COLOURS[k] for k in z], linewidths=0)
                if grid == 'clarke':
                    _draw_clarke(ax)
                else:
                    ax.plot([0, 400], [0, 400], 'k:', lw=0.8)
                    ax.set_xlim(0, 400)
                    ax.set_ylim(0, 400)
                    ax.set_aspect('equal')
                a = 100 * np.mean(z == 0)
                ab = 100 * np.mean(z <= 1)
                ax.set_title(f'{h} min  A {a:.0f}%  A+B {ab:.0f}%', fontsize=7)
                ax.tick_params(labelsize=6)
                if j == 0:
                    ax.set_ylabel(f'{lab}\n{"median" if kind == "median" else "band 25-75"}'
                                  '\nforecast mg/dL', fontsize=7)
                if r == len(rows) - 1:
                    ax.set_xlabel('CGM mg/dL', fontsize=7)
        fig.suptitle(('Clarke' if grid == 'clarke' else 'DTS') + ' error grid, zones A-E', y=1.0)
        fig.tight_layout()
        name = f'{grid}.png'
        fig.savefig(os.path.join(figdir, name), dpi=110, bbox_inches='tight')
        plt.close(fig)
        names.append(name)
    return names


def fig_cgega(scores, entries, figdir) -> str:
    plt = _plt()
    rows = [(k, lab, kind) for k, lab in entries for kind in ('median', 'band')]
    fig, axes = plt.subplots(len(rows), 3, squeeze=False, sharey=True,
                             figsize=(7.5, 1.6 * len(rows)))
    x = np.arange(len(HORIZON_MINUTES))
    for r, (k, lab, kind) in enumerate(rows):
        for c, reg in enumerate(CG_REGIONS):
            ax = axes[r][c]
            bottom = np.zeros(len(x))
            for part, col in (('ap', '#2ca02c'), ('be', '#bcbd22'), ('ep', '#d62728')):
                v = np.array([scores[k][str(h)][kind].get(f'cgega_{part}_{reg}') or 0.0
                              for h in HORIZON_MINUTES])
                ax.bar(x, v, bottom=bottom, color=col, width=0.7,
                       label=part.upper() if r == 0 and c == 0 else None)
                bottom += v
            ax.set_xticks(x, [str(h) for h in HORIZON_MINUTES])
            ax.set_ylim(0, 100)
            ax.grid(False)
            if r == 0:
                ax.set_title(f'{reg} region', fontsize=8)
            if c == 0:
                ax.set_ylabel(f'{lab}\n{"median" if kind == "median" else "band 25-75"}\n%',
                              fontsize=7)
            if r == len(rows) - 1:
                ax.set_xlabel('horizon min', fontsize=7)
    fig.legend(loc='upper right', ncol=3, fontsize=7)
    fig.suptitle('CG-EGA: accurate (AP), benign (BE), erroneous (EP)', y=1.0)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, 'cgega.png'), dpi=110, bbox_inches='tight')
    plt.close(fig)
    return 'cgega.png'


def _lines(ax, scores, tracks, get, band_too: bool = True) -> None:
    for tr in tracks:
        k, lab, col = tr[0], tr[1], tr[5]
        y = [get(scores[k][str(h)]['median']) for h in HORIZON_MINUTES]
        ax.plot(HORIZON_MINUTES, [np.nan if v is None else v for v in y], '-o', color=col,
                ms=3, label=f'{lab}, median')
        if band_too:
            y = [get(scores[k][str(h)]['band']) for h in HORIZON_MINUTES]
            ax.plot(HORIZON_MINUTES, [np.nan if v is None else v for v in y], '--s', color=col,
                    ms=3, label=f'{lab}, band')
    ax.set_xticks(HORIZON_MINUTES)
    ax.set_xlabel('horizon min')


def fig_horizon(scores, tracks, figdir) -> str:
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    _lines(axes[0], scores, tracks, lambda s: s['rmse'])
    axes[0].set_ylabel('RMSE mg/dL')
    _lines(axes[1], scores, tracks, lambda s: s['mard'])
    axes[1].set_ylabel('MARD %')
    axes[1].legend(fontsize=6, loc='upper left', bbox_to_anchor=(1.02, 1.0))
    fig.suptitle('Accuracy by horizon: median (solid) and band 25-75 projection (dashed)')
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, 'horizon.png'), dpi=110, bbox_inches='tight')
    plt.close(fig)
    return 'horizon.png'


def fig_detection(scores, tracks, figdir) -> str:
    plt = _plt()
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.4))
    for r, side in enumerate(('hypo', 'hyper')):
        for c, m in enumerate(('sens', 'ppv', 'mcc')):
            ax = axes[r][c]
            _lines(ax, scores, tracks, lambda s, side=side, m=m: s[side][m])
            ax.set_ylabel(f'{side} {m.upper() if m != "sens" else "sensitivity"}')
    axes[0][2].legend(fontsize=6, loc='upper left', bbox_to_anchor=(1.02, 1.0))
    fig.suptitle(f'Hypo (< {BG_HYPO_THRESHOLD:.0f}) and hyper (> {BG_HYPER_THRESHOLD:.0f}) '
                 f'detection: median (solid), band edge q{round(100 * HYPO_ALARM_QUANTILE_TAU)} / '
                 f'q{round(100 * HYPER_ALARM_QUANTILE_TAU)} (dashed)')
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, 'detection.png'), dpi=110, bbox_inches='tight')
    plt.close(fig)
    return 'detection.png'


def fig_reliability(scores, tracks, figdir) -> str:
    plt = _plt()
    fig, axes = plt.subplots(1, len(HORIZON_MINUTES), figsize=(10, 2.9), sharey=True)
    lv = 100 * np.array(QUANTILE_LEVELS)
    for j, h in enumerate(HORIZON_MINUTES):
        ax = axes[j]
        ax.plot([0, 100], [0, 100], 'k:', lw=0.8)
        for tr in tracks:
            ax.plot(lv, scores[tr[0]][str(h)]['coverage']['below'], '-o', color=tr[5], ms=3,
                    label=tr[1])
        ax.set_title(f'{h} min')
        ax.set_xlabel('quantile level %')
        ax.set_aspect('equal')
    axes[0].set_ylabel('CGM below the quantile %')
    axes[-1].legend(fontsize=6, loc='upper left', bbox_to_anchor=(1.02, 1.0))
    fig.suptitle('Band reliability: observed vs nominal')
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, 'reliability.png'), dpi=110, bbox_inches='tight')
    plt.close(fig)
    return 'reliability.png'


def fig_examples(d, examples, off, figdir, causal_shown: bool) -> str:
    plt = _plt()
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.4), squeeze=False)
    for n, ex in enumerate(examples[:6]):
        ax = axes[n % 2][n // 2]
        r, g = ex['row'], ex['given']
        tts, v = d['cgm'][d['keys'][r]]
        ts = d['ts'][r]
        sel = (tts >= ts - 3600) & (tts <= ts + 7200)
        ax.plot((tts[sel] - ts) / 60, v[sel], color='k', lw=1.2, label='CGM')
        zm = 5 * (np.arange(len(g['median'])) + 1)
        q = np.clip(g['median'][None, :] + off, BG_CLAMP_MIN, BG_CLAMP_MAX)
        ax.fill_between(zm, q[OUTER[0]], q[OUTER[1]], color='C0', alpha=0.12, lw=0,
                        label=f'band {round(100 * QUANTILE_LEVELS[OUTER[0]])}-'
                              f'{round(100 * QUANTILE_LEVELS[OUTER[1]])}')
        ax.fill_between(zm, q[LO], q[HI], color='C0', alpha=0.3, lw=0, label='band 25-75')
        ax.plot(zm, g['median'], color='C0', lw=1.4, label='median, insulin + carbs')
        if causal_shown and ex.get('causal') is not None:
            ax.plot(zm, ex['causal']['median'], color='C3', lw=1.2, ls='--',
                    label='median, past doses only')
        ctx = len(g['insulin']) - len(g['median'])
        xm = (np.arange(len(g['insulin'])) - (ctx - 1)) * 5
        keep = xm >= -60
        for dose, colour, mk, unit, lim, y, dy in ((g['carb'], 'C2', '^', 'g', 1.0, 32, 5),
                                                   (g['insulin'], 'C4', 'v', 'U', 0.3, 24, -9)):
            hit = np.flatnonzero(keep & (dose >= lim))
            ax.scatter(xm[hit], np.full(len(hit), y), marker=mk, color=colour, s=18)
            for k in hit:
                ax.annotate(f'{dose[k]:.0f}{unit}' if unit == 'g' else f'{dose[k]:.1f}{unit}',
                            (xm[k], y), xytext=(0, dy), textcoords='offset points', fontsize=6,
                            ha='center', color=colour)
        ax.axvline(0, color='0.6', lw=0.8)
        ax.axhline(BG_HYPO_THRESHOLD, color='0.8', lw=0.6)
        ax.axhline(BG_HYPER_THRESHOLD, color='0.8', lw=0.6)
        ax.set_xlim(-60, 120)
        ax.set_ylim(5, max(260.0, float(np.nanmax(v[sel])) + 20))
        sec = int(ts) % 86400
        ax.set_title(f"{ex['label']}, {sec // 3600:02d}:{sec % 3600 // 60:02d}", fontsize=8)
        if n % 2 == 1:
            ax.set_xlabel('minutes from forecast origin')
        if n // 2 == 0:
            ax.set_ylabel('mg/dL')
    axes[0][2].legend(fontsize=6, loc='upper left', bbox_to_anchor=(1.02, 1.0))
    fig.suptitle('Example forecasts: median case of each kind (carbs ^, insulin v)')
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, 'examples.png'), dpi=110, bbox_inches='tight')
    plt.close(fig)
    return 'examples.png'


def _f(v, nd: int = 1) -> str:
    return '-' if v is None else f'{v:.{nd}f}'


def tables(scores: dict, tracks, h: int) -> str:
    rows = [(tr, kind) for tr in tracks for kind in ('median', 'band')]

    def lab(tr, kind):
        return f'{tr[1]}, {"median" if kind == "median" else "band 25-75"}'
    acc = ['| Forecast | RMSE | MAE | MARD % | ME | gRMSE | Clarke A | Clarke A+B | DTS A | DTS A+B |',
           '| --- |' + ' ---: |' * 9]
    cg = ['| Forecast | ' + ' | '.join(f'{p.upper()} {r}' for r in CG_REGIONS
                                       for p in ('ap', 'be', 'ep')) + ' |',
          '| --- |' + ' ---: |' * 9]
    det = ['| Forecast | Hypo sens | Hypo PPV | Hypo MCC | Hyper sens | Hyper PPV | Hyper MCC |',
           '| --- |' + ' ---: |' * 6]
    for tr, kind in rows:
        s = scores[tr[0]][str(h)][kind]
        acc.append(f'| {lab(tr, kind)} | ' + ' | '.join(
            [_f(s['rmse']), _f(s['mae']), _f(s['mard']), f"{s['me']:+.1f}", _f(s['grmse']),
             _f(s['clarke_a']), _f(s['clarke_ab']), _f(s['dts_a']), _f(s['dts_ab'])]) + ' |')
        cg.append(f'| {lab(tr, kind)} | ' + ' | '.join(
            _f(s.get(f'cgega_{p}_{r}')) for r in CG_REGIONS for p in ('ap', 'be', 'ep')) + ' |')
        det.append(f'| {lab(tr, kind)} | ' + ' | '.join(
            _f(s[side][m], 2) for side in ('hypo', 'hyper') for m in ('sens', 'ppv', 'mcc')) + ' |')
    lo_pc, hi_pc = (round(100 * QUANTILE_LEVELS[k]) for k in OUTER)
    cov = [f'| Doses | 25-75 coverage % | {lo_pc}-{hi_pc} coverage % | 25-75 width | '
           f'{lo_pc}-{hi_pc} width | Pinball |', '| --- |' + ' ---: |' * 5]
    for tr in tracks:
        c = scores[tr[0]][str(h)]['coverage']
        cov.append(f"| {tr[1]} | {c['inner']:.1f} | {c['outer']:.1f} | {c['inner_width']:.1f} | "
                   f"{c['outer_width']:.1f} | {c['pinball']:.2f} |")
    return '\n\n'.join(['Accuracy and error grids, mg/dL and % in zone.', '\n'.join(acc),
                        'CG-EGA, % of forecasts in each region.', '\n'.join(cg),
                        'Excursion detection. The band rows read the alarm edges, not the '
                        'projection.', '\n'.join(det),
                        'Band coverage, nominal 50% and 90%.', '\n'.join(cov)])


def render(key: str, descs: dict, tracks, scores: dict, figs: list[str], anchored: float) -> str:
    title, family, text, *base = MODELS[key]
    licence = base[0].lower() if base else 'mit'
    front = ['---', f'license: {licence}', 'library_name: executorch',
             'pipeline_tag: time-series-forecasting',
             'tags: [blood-glucose, type-1-diabetes, cgm, executorch, xnnpack, t1dm-zoo-1]']
    upstream = ''
    if base:
        hub = base[1].format(base[2])
        front.append(f'base_model: {hub}')
        upstream = f'Fine-tuned from [{hub}](https://huggingface.co/{hub}) ({base[0]}).\n\n'
    front.append('---')
    d = descs[False]
    files = '\n'.join(f'| `{x["id"]}` | {"zeroed" if x["causal"] else "given"} | '
                      f'`{x["id"]}.descriptor.json`, `{x["artifact"]}` | {x["ctx_steps"]} |'
                      for x in (descs[False], descs[True]))
    doses = ('The model reads glucose only, so every dose setting gives the same forecast.'
             if len(tracks) == 1 else
             'Dose settings: the given-doses model fed insulin and carbs, insulin only, carbs '
             'only or no doses (the others zeroed at its input, before and after the origin), '
             'and the causal model, which sees doses before the origin only.')
    reach = ('Every origin carries a model forecast.' if anchored == 100.0 else
             f'{anchored:.1f}% of origins carry a model forecast; the rest carry the last reading.')
    per_h = []
    for h in HORIZON_MINUTES:
        body = tables(scores, tracks, h)
        per_h.append(f'### {h} min\n\n{body}' if h == 60 else
                     f'<details>\n<summary>{h} min</summary>\n\n{body}\n\n</details>')
    fig_md = '\n\n'.join(f'![{f[:-4]}](figures/{f})' for f in figs)
    return f"""{chr(10).join(front)}

# {title} - MetaboNet

{DISCLAIMER}

{family}. {text} Forecasts blood glucose every 5 minutes for the next {d['zone_steps'] * 5}
minutes, in mg/dL: a median, and a band at quantile levels
{', '.join(str(q) for q in d['quantile_levels'])} placed around it by fixed per-step offsets.

{upstream}Trained on the [MetaboNet]({METABONET}) training split and DiaData. Part of the
[polyphemus-ai]({SOURCE}) zoo; runs on Android in [polyphemus-android]({DROID}).

## Files

ExecuTorch, XNNPACK, fp32. Descriptor format `{d['format']}`, defined in
[SPEC/zoo.md]({SPEC}).

| Id | Doses after the forecast origin | Files | Context (5 min steps) |
| --- | --- | --- | ---: |
{files}

## Evaluation

[MetaboNet]({METABONET}) live leaderboard. {reach} {doses}

Each forecast is scored twice: the median, and the band projection, the point of the 25-75 band
nearest the CGM value. Hypo is below {BG_HYPO_THRESHOLD:.0f} mg/dL and hyper above
{BG_HYPER_THRESHOLD:.0f}; on the band rows a hypo alarm is the
q{round(100 * HYPO_ALARM_QUANTILE_TAU)} edge below the threshold, a hyper alarm the
q{round(100 * HYPER_ALARM_QUANTILE_TAU)} edge above it. Per-horizon values are in `metrics.json`.

{fig_md}

## Scores

{chr(10).join(chr(10) + p for p in per_h)}
"""


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('model')
    p.add_argument('--runs', required=True)
    p.add_argument('--exported', required=True)
    p.add_argument('--cache', required=True)
    p.add_argument('--template', required=True)
    p.add_argument('--truth', required=True)
    p.add_argument('--out', required=True)
    args = p.parse_args()
    import leaderboard
    from export_submission import _write
    from finetune_data import FinetuneCache
    from zoo.run import Template

    key = args.model
    descs = {}
    for causal in (False, True):
        mid = 'zoo-' + key.replace('_', '-') + ('-causal' if causal else '')
        with open(os.path.join(args.exported, f'{mid}.descriptor.json')) as f:
            descs[causal] = json.load(f)
    if list(descs[False]['quantile_levels']) != list(QUANTILE_LEVELS):
        raise SystemExit('descriptor quantile levels differ from config.QUANTILE_LEVELS')
    offs_of = {c: np.asarray(descs[c]['band_offsets_mgdl'], np.float64) for c in descs}
    models = {c: load_model(key, args.runs, c) for c in (False, True)}
    tracks = TRACKS if models[False].reads_doses else GLUCOSE_ONLY
    cache = FinetuneCache(args.cache)
    tpl = Template(args.template, 1, cache)
    work = os.path.join(args.out, 'work')
    figdir = os.path.join(args.out, 'figures')
    os.makedirs(work, exist_ok=True)
    os.makedirs(figdir, exist_ok=True)
    entries, anchored = [], None
    for tr in tracks:
        pred, anc = predict(models[tr[2]], cache, tpl, tr)
        anchored = anc if anchored is None else anchored
        path = os.path.join(work, f'{tr[0]}.parquet')
        _write(tpl.table, pred, tpl.n_rows, HORIZON_MINUTES, path)
        entries.append({'key': tr[0], 'label': tr[1], 'family': MODELS[key][1], 'path': path})
        print(f'{key}: predicted {tr[1]}', flush=True)
    d = leaderboard.load_track({'truth': args.truth, 'cache': args.cache, 'entries': entries})
    offs = [offs_of[tr[2]] for tr in tracks]
    scores = {tr[0]: score(d, i, offs[i]) for i, tr in enumerate(tracks)}
    with open(os.path.join(args.out, 'metrics.json'), 'w') as f:
        json.dump({'tracks': {tr[0]: tr[1] for tr in tracks}, 'scores': scores}, f, indent=1)

    grid_entries = [(0, tracks[0][1])] + ([(len(tracks) - 1, tracks[-1][1])]
                                          if len(tracks) > 1 else [])
    figs = fig_grids(d, grid_entries, offs, figdir)
    figs.append(fig_cgega(scores, [(tracks[i][0], lab) for i, lab in grid_entries], figdir))
    figs += [fig_horizon(scores, tracks, figdir), fig_detection(scores, tracks, figdir),
             fig_reliability(scores, tracks, figdir)]
    examples = []
    for label, row in pick_examples(d, 0, anchored):
        g = dense(models[False], cache, tpl, row, tracks[0])
        if g is not None:
            c = dense(models[True], cache, tpl, row, TRACKS[-1]) if len(tracks) > 1 else None
            examples.append({'label': label, 'row': row, 'given': g, 'causal': c})
    if examples:
        figs.insert(0, fig_examples(d, examples, offs_of[False], figdir, len(tracks) > 1))
    with open(os.path.join(args.out, 'README.md'), 'w') as f:
        f.write(render(key, descs, tracks, scores, figs, 100 * float(anchored.mean())))
    print(f'{key}: card in {args.out}', flush=True)


if __name__ == '__main__':
    main()

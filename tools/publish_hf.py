"""Publish exported zoo models to the Hugging Face Hub, one repo per model, in one collection.

python tools/publish_hf.py --exported exported_zoo --runs zoo_runs [--public] [--dry-run]
Each repo holds both tracks, ``zoo-<m>`` and ``zoo-<m>-causal`` (SPEC/zoo.md), and a model card.
"""
from __future__ import annotations

import argparse
import json
import os

COLLECTION = 'blood-glucose-forecasters'
SPEC = 'https://github.com/0xdeadf1sh/T1DMCOMMON/blob/main/SPEC/zoo.md'
SOURCE = 'https://github.com/0xdeadf1sh/T1DMAI'
HORIZONS = ('30', '60', '90', '120')

CHRONOS = ('Apache-2.0', 'amazon/chronos-bolt-{}')
TIMESTRAL = ('Apache-2.0', 'mistralai/Timestral-{}')
MODELS = {
    'persistence': ('Persistence', 'Baseline', 'Last reading carried forward.'),
    'linear_extrapolation': ('Linear extrapolation', 'Baseline',
                             'Straight line through the last few readings.'),
    'ridge_ar': ('AR (ridge)', 'Classical', 'Linear regression on recent glucose.'),
    'ridge_arx': ('ARX (ridge)', 'Classical',
                  'Linear regression on recent glucose, insulin and carbs.'),
    'arima': ('ARIMA', 'Classical', 'Glucose only.'),
    'sarimax': ('SARIMAX', 'Classical', 'With insulin and carbs.'),
    'kalman': ('Kalman filter', 'Classical', 'Damped local linear trend.'),
    'svr': ('SVR', 'Classical', 'Glucose, insulin and carbs.'),
    'gp': ('Sparse GP', 'Classical', '1000 inducing points.'),
    'xgboost': ('XGBoost', 'Classical', 'Glucose, insulin and carbs.'),
    'lightgbm': ('LightGBM', 'Classical', 'Same features, depth, rate and rounds as XGBoost.'),
    'minirocket': ('MiniRocket', 'Classical',
                   'Random-kernel features over 6 hours of glucose, insulin and carbs, plus the '
                   'last reading and binned doses, into ridge regression per step.'),
    'lstm': ('LSTM', 'Deep', '2 hours of history.'),
    'lstm_15h': ('LSTM (15 h)', 'Deep', 'Two layers of 128 over 15 hours.'),
    'glunet': ('GluNet', 'Deep', 'Dilated causal convolutions over 4 hours.'),
    'patchtst': ('PatchTST', 'Deep', 'Patch transformer.'),
    'nhits': ('N-HiTS', 'Deep', 'Hierarchical interpolation MLP.'),
    'chronos_bolt_tiny_ft': ('Chronos-Bolt tiny, fine-tuned', 'Foundation',
                             '9M parameters, glucose only.', *CHRONOS, 'tiny'),
    'chronos_bolt_mini_ft': ('Chronos-Bolt mini, fine-tuned', 'Foundation',
                             '21M parameters, glucose only.', *CHRONOS, 'mini'),
    'timestral_5m_ft': ('Timestral 5M, fine-tuned', 'Foundation',
                        'Past insulin and carbs.', *TIMESTRAL, '5M'),
    'timestral_28m_ft': ('Timestral 28M, fine-tuned', 'Foundation',
                         'Past insulin and carbs.', *TIMESTRAL, '28M'),
    'timestral_123m_ft': ('Timestral 123M, fine-tuned', 'Foundation',
                          'Past insulin and carbs.', *TIMESTRAL, '123M'),
    'timestral_209m_ft': ('Timestral 209M, fine-tuned', 'Foundation',
                          'Past insulin and carbs.', *TIMESTRAL, '209M'),
}

DISCLAIMER = """> [!CAUTION]
> **Research and educational use only - not a medical device.** This model is a research
> artifact. It is **not** clinically validated, has **no** regulatory clearance, and its output is
> a forecast of research signals, not medical advice. It **must not** be used to make medical,
> diagnostic, or treatment decisions, to calculate or adjust insulin doses, or to manage diabetes
> in any way. For medical guidance consult a qualified healthcare professional. The weights are
> provided "as is", without warranty of any kind."""


def repo_name(key: str) -> str:
    return key.replace('_', '-') + '-metabonet'


def scores_table(runs: str, key: str) -> str:
    lines = ['| Track | ' + ' | '.join(f'RMSE {h}' for h in HORIZONS) + ' | '
             + ' | '.join(f'DTS-A {h}' for h in HORIZONS) + ' |',
             '| --- |' + ' ---: |' * (2 * len(HORIZONS))]
    for causal, track in ((False, 'Doses after the origin given'),
                          (True, 'Doses after the origin zeroed')):
        path = os.path.join(runs, key + ('_causal' if causal else ''), 'scores.json')
        with open(path) as f:
            o = json.load(f)['overall']
        lines.append(f'| {track} | ' + ' | '.join(f"{o[h]['rmse']:.2f}" for h in HORIZONS) + ' | '
                     + ' | '.join(f"{o[h]['dts_a']:.1f}" for h in HORIZONS) + ' |')
    return '\n'.join(lines)


def card(key: str, runs: str, descs: dict) -> str:
    title, family, text, *base = MODELS[key]
    licence = base[0].lower() if base else 'mit'
    front = ['---', f'license: {licence}', 'library_name: executorch',
             'pipeline_tag: time-series-forecasting',
             'tags: [blood-glucose, type-1-diabetes, cgm, executorch, xnnpack, t1dm-zoo-1]']
    upstream = ''
    if base:
        hub = base[1].format(base[2])
        front.append(f'base_model: {hub}')
        upstream = f'\nFine-tuned from [{hub}](https://huggingface.co/{hub}) ({base[0]}).\n'
    front.append('---')
    d = descs[False]
    files = '\n'.join(f'| `{x["id"]}` | {"zeroed" if x["causal"] else "given"} | '
                      f'`{x["id"]}.descriptor.json`, `{x["artifact"]}` | {x["ctx_steps"]} |'
                      for x in (descs[False], descs[True]))
    return f"""{chr(10).join(front)}

# {title} - MetaboNet

{DISCLAIMER}

{family}. {text} Forecasts blood glucose every 5 minutes for the next {d['zone_steps'] * 5}
minutes, in mg/dL, as a median plus a band at quantile levels
{', '.join(str(q) for q in d['quantile_levels'])}.
{upstream}
Trained on the MetaboNet training split and DiaData. Part of the
[T1DMAI]({SOURCE}) zoo; runs on Android in T1DMDROID.

## Files

ExecuTorch, XNNPACK, fp32. Descriptor format `{d['format']}`, defined in
[SPEC/zoo.md]({SPEC}).

| Id | Doses after the forecast origin | Files | Context (5 min steps) |
| --- | --- | --- | ---: |
{files}

## Scores

MetaboNet live leaderboard, RMSE in mg/dL and DTS error grid zone A in %, by horizon in minutes.

{scores_table(runs, key)}
"""


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--exported', required=True)
    p.add_argument('--runs', required=True)
    p.add_argument('--only', nargs='*', default=None)
    p.add_argument('--public', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()
    from huggingface_hub import CommitOperationAdd, HfApi
    api = HfApi()
    user = api.whoami()['name']
    collection = None
    for key in args.only or MODELS:
        descs = {}
        for causal in (False, True):
            mid = 'zoo-' + key.replace('_', '-') + ('-causal' if causal else '')
            path = os.path.join(args.exported, f'{mid}.descriptor.json')
            if os.path.isfile(path):
                with open(path) as f:
                    descs[causal] = json.load(f)
        if len(descs) < 2:
            print(f'{key}: skipped, {2 - len(descs)} track(s) not exported', flush=True)
            continue
        repo = f'{user}/{repo_name(key)}'
        text = card(key, args.runs, descs)
        files = [(os.path.join(args.exported, f), f) for d in descs.values()
                 for f in (f'{d["id"]}.descriptor.json', d['artifact'])]
        if args.dry_run:
            print(f'--- {repo}\n{text}\n' + '\n'.join(f for _, f in files), flush=True)
            continue
        api.create_repo(repo, private=not args.public, exist_ok=True)
        ops = [CommitOperationAdd(remote, local) for local, remote in files]
        ops.append(CommitOperationAdd('README.md', text.encode()))
        api.create_commit(repo, ops, commit_message=f'Publish {MODELS[key][0]} trained on MetaboNet')
        if collection is None:
            collection = api.create_collection(COLLECTION, private=not args.public, exists_ok=True)
        api.add_collection_item(collection.slug, repo, 'model', exists_ok=True)
        print(f'{repo}: published', flush=True)
    if collection is not None:
        print(f'collection: https://huggingface.co/collections/{collection.slug}', flush=True)


if __name__ == '__main__':
    main()

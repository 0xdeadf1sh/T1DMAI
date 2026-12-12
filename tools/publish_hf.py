"""Publish exported zoo models to the Hugging Face Hub, one repo per model, in one collection.

python -m tools.publish_hf --exported E --cards C [--only KEY ...] [--public]
Each repo holds both tracks, ``zoo-<m>`` and ``zoo-<m>-causal`` (SPEC/zoo.md), and the card
``tools.zoo_card`` wrote to ``C/<m>``: README.md, figures/ and metrics.json."""
from __future__ import annotations

import argparse
import json
import os

COLLECTION = 'blood-glucose-forecasters'
SPEC = 'https://github.com/0xdeadf1sh/polyphemus-common/blob/main/SPEC/zoo.md'
SOURCE = 'https://github.com/0xdeadf1sh/polyphemus-ai'
DROID = 'https://github.com/0xdeadf1sh/polyphemus-android'
METABONET = 'https://metabo-net.org/'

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
> Research use only: not a medical device, not clinically validated, and never to be used for
> treatment or insulin-dosing decisions."""


def repo_name(key: str) -> str:
    return key.replace('_', '-') + '-metabonet'


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--exported', required=True)
    p.add_argument('--cards', required=True)
    p.add_argument('--only', nargs='*', default=None)
    p.add_argument('--public', action='store_true')
    args = p.parse_args()
    from huggingface_hub import CommitOperationAdd, HfApi
    api = HfApi()
    user = api.whoami()['name']
    collection = None
    for key in args.only or MODELS:
        card = os.path.join(args.cards, key)
        if not os.path.isfile(os.path.join(card, 'README.md')):
            print(f'{key}: skipped, no card', flush=True)
            continue
        files = [(os.path.join(card, 'README.md'), 'README.md'),
                 (os.path.join(card, 'metrics.json'), 'metrics.json')]
        files += [(os.path.join(card, 'figures', f), f'figures/{f}')
                  for f in sorted(os.listdir(os.path.join(card, 'figures')))]
        for causal in (False, True):
            mid = 'zoo-' + key.replace('_', '-') + ('-causal' if causal else '')
            path = os.path.join(args.exported, f'{mid}.descriptor.json')
            with open(path) as f:
                art = json.load(f)['artifact']
            files += [(path, os.path.basename(path)), (os.path.join(args.exported, art), art)]
        repo = f'{user}/{repo_name(key)}'
        api.create_repo(repo, private=not args.public, exist_ok=True)
        api.create_commit(repo, [CommitOperationAdd(remote, local) for local, remote in files],
                          commit_message=f'Publish {MODELS[key][0]} trained on MetaboNet')
        if collection is None:
            # The Hub rate-limits create_collection even when exists_ok finds one.
            collection = next((c for c in api.list_collections(owner=user, limit=100)
                               if c.title == COLLECTION), None)
        if collection is None:
            collection = api.create_collection(COLLECTION, private=not args.public)
        api.add_collection_item(collection.slug, repo, 'model', exists_ok=True)
        print(f'{repo}: published', flush=True)
    if collection is not None:
        print(f'collection: https://huggingface.co/collections/{collection.slug}', flush=True)


if __name__ == '__main__':
    main()

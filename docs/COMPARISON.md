# Cross-model comparison

`compare.py` at the repository root reads the trained-model tree under
`models/`, one directory per capacity, and writes one comparison under
`comparison/`. A single trained-checkpoint root keeps the GUI and this script
agreed on which checkpoint `medium` names.

## Layout

```
models/
└── nano/  small/  medium/
    ├── checkpoints/            polyphemus_best.pt and the periodic step snapshots
    ├── figures/                per-model training figures and summary.json
    ├── logs/                   training and validation logs, resolved config
    └── metrics_sim/
        ├── sim/                evaluation on the simulator
        └── *.json              probe results

compare.py                      cross-model comparison script (repository root)
comparison/                     written by compare.py
├── figures/                    20 PNG figures at 300 dpi
└── data/                       7 JSON files
```

`.gitignore` excludes the trained-model trees and `comparison/`, which training,
evaluation and `compare.py` produce. `compare.py` and this document are tracked.

## The capacity ladder

| Size | Architecture | Parameters |
| --- | --- | ---: |
| nano | D=32, 2L, 2H, FFN=128 | 38,775 |
| small | D=64, 4L, 4H, FFN=256 | 282,583 |
| medium | D=128, 8L, 8H, FFN=512 | 2,171,799 |

Trainable parameters, measured by instantiating each capacity at
`PATCH_DIM = PATCH_SIZE × N_INPUT_FEATURES = 24`.

- The head's step-state weights are a fixed cached matrix, not a stored tensor.
- The head's final `Linear` emits `1 + 2·N_SPREADS` values for one 5-minute
  step, so its width does not scale with `PATCH_SIZE`.
- A capacity is set by `D_MODEL`, `N_LAYERS` and `N_HEADS`; `FFN_DIM`,
  `BG_HEAD_HIDDEN` and `TIME_PROBE_HIDDEN` are multiples of `D_MODEL`.
  `resize_model.py` prints the count for any of them.

Wall-clock and peak memory are not listed: none has been measured on this
architecture (RoPE-only position, a bool attention mask passed to SDPA rather
than a per-layer additive float, and a BG head that slices the trailing
`PREDICTION_PATCHES` rows).

## Evaluation source

Fresh polyphemus-sim patients, at seeds disjoint from the calibration pool.
Headline horizons: 30, 60 and 120 minutes. The horizon sweep reaches 480 minutes.

## compare.py

```bash
python compare.py                      # writes comparison/
python compare.py --out DIR --dpi 300
```

Reads checkpoints, metric directories and training logs; writes figures and
JSON, no markdown. Palette and figure chrome come from `metrics/figstyle.py`, the
suite's single copy.

A capacity with no checkpoint is skipped; its parameter count and architecture
version are null in `models.json`.

### Reporting basis

`metrics/core/suite.py` scores each horizon on two bases, which are not
interchangeable:

- **median line** — the point forecast `f_inv(median)`. Published point-forecast
  numbers use this basis; `compare.py` reports it as headline accuracy for RMSE,
  MAE, MARD, Clarke zones and skill.
- **band-scored** — computed on `clip(true, q_lo, q_hi)`, which charges zero
  error wherever the truth lies inside the 50% band. A band-geometry diagnostic,
  not comparable to a point forecast.

Two families have no median-line form and are band-scored: CG-EGA, which scores
the band projection, and hypo/hyper detection, which keys off the τ alarm band
edges. Every record in `comparison/data/` has a `basis` field.

### Figures

| File | Contents |
| --- | --- |
| `fig01_capacity_and_cost` | parameters, wall-clock, throughput, peak memory |
| `fig02_pretrain_dynamics` | loss, validation loss, overfit ratio, gradient norm, step time |
| `fig03_rmse` | median-line point RMSE across the ladder |
| `fig04_mard` | median-line MARD across the ladder |
| `fig05_skill_vs_persistence` | skill against a last-value baseline |
| `fig06_rmse_vs_horizon` | RMSE over the 30–480 minute sweep, with persistence |
| `fig07_reporting_basis_gap` | band-scored headline against the median line |
| `fig08_scaling_law` | RMSE against capacity, fitted as a power law |
| `fig09_clarke_zones` | Clarke zones A, A+B and D at 60 minutes |
| `fig10_cgega` | CG-EGA by glycaemic region |
| `fig11_hypo_detection` | hypoglycaemia recall and precision |
| `fig12_hyper_detection` | hyperglycaemia recall and precision |
| `fig13_threshold_sweep` | hypo precision–recall over the alarm offset sweep |
| `fig14_night_onset` | overnight excursion onset |
| `fig16_conformal` | split-conformal interval width and realized coverage |
| `fig17_cqr_calibration` | raw against CQR-calibrated coverage and hypo escape |
| `fig18_band_geometry` | 50% band coverage and width |
| `fig21_whatif_dose_response` | counterfactual carbohydrate and insulin dose response |
| `fig22_whatif_quality` | sign correctness and monotonicity of that response |
| `fig27_ranking` | every capacity ranked by pooled RMSE |

Numbers have gaps: the number is part of a stable filename, so links to it stay
valid. `fig23_empty_future` is written only where a source carries raw
carb/bolus events to strip; simulator segments do not probe that arm, so the
figure is skipped.

### Data

| File | Contents |
| --- | --- |
| `index.json` | ladder definition, basis glossary, file inventory |
| `models.json` | architecture, parameters, optimization settings, cost |
| `metrics_long.json` | tidy long-form table; one row per size, horizon, metric and basis |
| `metrics_pooled.json` | window-weighted pooling across the evaluation sources |
| `rankings.json` | capacities ranked per horizon |
| `scaling.json` | fitted power-law exponent of RMSE against parameter count |
| `uncertainty.json` | conformal, CQR and band-geometry results |

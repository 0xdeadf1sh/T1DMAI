# polyphemus-ai — usage

An encoder-only transformer that forecasts blood glucose for Type 1 Diabetes
from what a phone can observe: CGM, the carbohydrate the patient guessed, and
the insulin they think they took. It returns seven quantiles over any withheld
stretch of glucose; the trailing case is the next two hours.

Trained on synthetic traces from [polyphemus-sim](https://github.com/0xdeadf1sh/polyphemus-sim).
Exports to ExecuTorch or LiteRT and runs on-device in
[polyphemus-android](https://github.com/0xdeadf1sh/polyphemus-android).

> [!CAUTION]
> Research use only: not a medical device, not clinically validated, and never to be used for
> treatment or insulin-dosing decisions.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../screenshots/forecast-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="../screenshots/forecast.png">
  <img alt="A forecast over the two-hour horizon with its quantile bands" src="../screenshots/forecast.png">
</picture>


## Table of contents

- [Architecture](#architecture)
- [Forecast objective](#forecast-objective)
- [Risk space](#risk-space)
- [Inputs and outputs](#inputs-and-outputs)
- [Training](#training)
- [Inference modes](#inference-modes)
- [Capacity](#capacity)
- [Scoring rules and protocols](#scoring-rules-and-protocols)
- [Other tools](#other-tools)
- [Simulator cache](#simulator-cache)
- [Real-world data: MetaboNet](#real-world-data-metabonet)
- [Resizing the model](#resizing-the-model)
- [Exporting for on-device inference](#exporting-for-on-device-inference)
- [Interactive GUI](#interactive-gui)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Testing](#testing)
- [Documentation](#documentation)
- [References](#references)
- [Related projects](#related-projects)
- [License](#license)


## Architecture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../screenshots/architecture-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="../screenshots/architecture.png">
  <img alt="Architecture diagram" src="../screenshots/architecture.png">
</picture>

- **Tokens**: six 5-minute samples per 30-minute token; pre-norm transformer
  with rotary position embeddings and QK-normalisation.
- **Mask**: horizon tokens and context tokens with no measured glucose are
  masked. Visible tokens cannot read masked ones, so no prediction feeds the
  evidence; masked tokens read every real token. The mask is a per-sample
  boolean built from each masked patch's bit.
- **Glucose head**: per 5-minute step over the horizon (the last four tokens).
  Each step's input is a learned weighted sum of five nodes (last context token
  plus four horizon tokens), initialised as a uniform cubic B-spline at the
  step's position. One shared MLP maps it to a median offset from the anchor and
  six spreads. At initialisation the forecast is flat persistence.
- **Quantiles**: spreads pass a softplus and a floor, then accumulate, so the
  seven levels are strictly ordered. The band widens with the square root of
  distance from the origin.
- **Anchor**: the last observed glucose, final step of the last context patch.
- **Time-of-day probe**: classifies each horizon patch into twelve two-hour
  bins with no clock input. It does not touch the forecast; its gradient makes
  the shared trunk encode circadian phase.
- **Patient-agnostic**: no per-patient vector; identity comes from the
  24–168 hour context.

Every dimension is in `config.py`; `resize_model.py` rewrites it.


## Forecast objective

A window is 24–168 hours of context plus a two-hour horizon (the last
`PREDICTION_PATCHES` patches). Horizon patches withhold glucose and set a bit
saying so; carbohydrate and insulin keep their announced values. The head emits
a fan for every horizon patch in one pass. There is no other task.

On a simulator-cache sample the horizon is the row's behaviour-off
counterfactual tail, so its doses and glucose come from one arm.

The same bit marks a context sensor gap. A gap patch keeps its logged doses, is
hidden from visible patches, and is not predicted. The last context patch is
never a gap, since the anchor is read off it.

Specified suite-wide in
[polyphemus-common/SPEC/inference.md](https://github.com/0xdeadf1sh/polyphemus-common/blob/main/SPEC/inference.md);
mapped onto this repository in [docs/INFERENCE.md](INFERENCE.md).


## Risk space

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../screenshots/risk-space-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="../screenshots/risk-space.png">
  <img alt="The Kovatchev risk transform and the loss asymmetry it creates" src="../screenshots/risk-space.png">
</picture>

The model forecasts the Kovatchev risk transform of mg/dL, which stretches the
hypoglycemic range and compresses the high one. It is re-anchored so
`f(40) = −√10` and `f(400) = +√10`, zero near 128 mg/dL. Glucose is clamped to
the simulator's physical bounds first; those reach further below 40 than above
400, so the realised range is asymmetric.

An error at 60 mg/dL costs several times more loss than the same error at 300.
No loss term targets hypoglycemia; the asymmetry is the geometry alone. Input,
output, target and loss share this space; only reporting converts to mg/dL.


## Inputs and outputs

Four features per 5-minute step:

| Feature | Units | Transform |
| --- | --- | --- |
| CGM glucose | mg/dL | Kovatchev `f`, then z-score |
| carbohydrate | g / step | `log1p`, then z-score |
| insulin (basal + bolus) | U / step | `log1p`, then z-score |
| glucose withheld | bit | none |

- Carbohydrate is guessed grams at guessed glycaemic index; insulin is the dose
  injected, not what the site delivered.
- `log1p` keeps the dense basal baseline near-linear and compresses rare spikes.
- The withheld bit is set on every step of a horizon patch or unmeasured context
  patch, and has no normalization statistics (three normalized channels).
- A patch is `PATCH_DIM = PATCH_SIZE × N_INPUT_FEATURES` values, step-major.
- Simulator latents (insulin sensitivity, hepatic glucose output) and
  time-of-day are not inputs: a real CGM cannot supply them.
- Horizon patches carry the plan's absorption and action curves, so the model is
  always conditioned on a declared plan and what-if needs no separate mode.

### Point-event layout

`--inputs events` on `train.py` and `finetune.py` puts each dose at its step
instead of as a curve, ten features per step:

| Feature | Units | Transform |
| --- | --- | --- |
| CGM glucose | mg/dL | Kovatchev `f`, then z-score |
| `carb_g`, `bolus_u`, `basal_u` | g, U, U | `log1p`, then z-score |
| `carb_gi` | glycaemic index | `ln(x / 50)` on a dosed step, 0 elsewhere |
| `bolus_peak_min`, `basal_peak_min` | minutes to peak action | `ln(x / 60)` on a dosed step, 0 elsewhere |
| `bolus_dur_h`, `basal_dur_h` | hours of action | `ln(x / 5)` on a dosed step, 0 elsewhere |
| glucose withheld | bit | none |

Same-step doses are summed, descriptors dose-weighted. Pump basal carries its
rapid insulin's descriptors; a long-acting injection its own. Channel list:
`polyphemus_sim.simulator.EVENT_CHANNELS`; default layout:
`config.INPUT_LAYOUT_DEFAULT`. A checkpoint accepts only the layout it is
stamped with.

The output is `(q_tau, median)` in risk space: a seven-level fan per 5-minute
horizon step, anchored on the last reading. Levels and their ascending order are
fixed in
[polyphemus-common/SPEC/invariants.md](https://github.com/0xdeadf1sh/polyphemus-common/blob/main/SPEC/invariants.md)
§6, since consumers index the fan by position. Inference inverts to mg/dL.


## Training

Batches are simulated on the fly or drawn from a cache. Each window ends at its
row's boundary, where the counterfactual tail begins; context is re-rolled per
sample between 84 and 168 hours. Rows start at a random hour, so one model
covers day and night.

- **Blind policy** (`config.BLIND` or `--blind` on `train.py`/`finetune.py`):
  horizon patches also withhold carbohydrate and insulin at their no-dose value;
  context gaps keep logged doses. Validation matches and skips the
  counterfactual probe. Stored as `masked_channel_policy`; resume or fine-tune
  across policies is refused.
- **Curves-only tools**: `calibrate_conformal.py`, `metrics/`, `gui.py`,
  `make_readme_figures.py` and the `inference.py` demo exit under `events`,
  naming `POLYPHEMUS_INPUT_LAYOUT`. They refuse a checkpoint of the other layout
  or another `max_context_patches`; those that announce horizon doses refuse a
  blind checkpoint. `model_health.py` restarts under the checkpoint's layout.

Loss, all in risk space:

| Term | On | Notes |
| --- | --- | --- |
| Pinball | all seven levels | calibrates each level, pins the median |
| DILATE | median | soft-DTW divergence + temporal distortion: an excursion a step early is not scored as wrong; temporal term is a directional derivative, no alignment matrix |
| MSE | median | shares DILATE's slot: `(1 − MSE_ALPHA)·DILATE + MSE_ALPHA·MSE`, `MSE_ALPHA` 0 = DILATE only, 1 = MSE only, default 0.5 |
| Curvature | median | mean squared second difference × `CURVATURE_LAMBDA`; prices the texture warping-invariant soft-DTW would buy, against the simulator's noise-free roughness; outside the fusion; inert at 0 |

Pinball and the DILATE/MSE slot are fused by Kendall-Gal homoscedastic
uncertainty weights (two learned log-variance scalars).

- **Optimisers**: Muon for `ndim ≥ 2` (patch embedding included); AdamW for
  1-D parameters and the two loss scalars. Muon decay is schedule-corrected
  (AdamC), removing the end-of-schedule gradient-norm rise; equal to plain
  decoupled decay at peak LR.
- **Weight EMA** for validation, since threshold metrics such as hypo recall
  react to parameter jitter; training uses live weights.
- **Raw signals**: no smoothing; the same post-noise glucose is input, target
  and anchor.
- **Precision**: fp32, no autocast or gradient checkpointing. CUDA leaves TF32
  matmul on unless `DETERMINISTIC = True`. DILATE's DP runs in fp64.
- **Disjoint partitions**: train, validation and conformal calibration use
  non-overlapping pool slabs (cache) or disjoint seed bands (on the fly), so a
  held-out seed cannot reproject onto a training row.

### Validation

Every `VALIDATION_INTERVAL` steps, one forward per batch; the checkpoint is
selected on the validation training objective. `logs/validation_log.csv` is the
full record. The printed table shows per-horizon RMSE/MAE/MARD, band coverage
and width, median roughness, amplitude and excursion shape, the conformal
probe, Clarke and DTS zones (pooled and per horizon), CG-EGA by region,
band-edge hypo/hyper detection (pooled and per 30 minutes), the nocturnal pair,
time-in-range error, the counterfactual dose-response probe and the clock probe.
CSV only: the [proper scoring rules](#scoring-rules-and-protocols), the hypo
alarm curve, and nocturnal duplicates.

From a cache, figures are also split by tail arm and boundary dose size, with
the truth's roughness beside the model's. A paired reading gives, over rows
whose `none` arm drops below 70 mg/dL, the share whose `carbs` arm does not —
off the truth and off the model's two medians. Windows with no cache row carry
arm `-1` and join no group.

```bash
# simulate on the fly
python train.py --master-seed 42 --total-steps 100000 --batch-size 512

# or from a pre-generated pool — see Simulator cache
python train.py --cache-path simulator_cache --total-steps 100000

# two runs side by side, each with its own checkpoints/ and logs/
python train.py --cache-path simulator_cache --run-dir runs/baseline
```

`--max-bolus-only-u U` (experimental, off by default): a bolus-only draw from a
row whose boundary bolus exceeds `U` redraws over the other three arms.
`bolus_carbs`, validation and calibration are never capped, so capped and
uncapped runs score on the same windows.

Checkpoints are stamped `arch_version` `risk-v7`; resume and export refuse any
other.


## Inference modes

All through `inference.py`; [docs/INFERENCE.md](INFERENCE.md) maps the contract
and points at the suite-wide specification in
[polyphemus-common](https://github.com/0xdeadf1sh/polyphemus-common), which
non-PyTorch runtimes implement.

- **Single pass**: 24–168 h of context in, two hours of seven quantiles per
  5-minute step out. Upcoming doses may be announced. Withheld context patches
  are CGM gaps; the last context patch must be measured.
- **What-if**: the same forward with a different horizon plan ("40 g at six").
  A no-dose baseline is another call.
- **Rolling**: beyond one window, the median is fed back and the model reruns.
  Each level carries its accumulated offset across the seam and adds the next
  spread in quadrature, so uncertainty grows monotonically.


## Capacity

Set by `D_MODEL`, `N_LAYERS`, `N_HEADS`; `FFN_DIM`, `BG_HEAD_HIDDEN` and
`TIME_PROBE_HIDDEN` scale with `D_MODEL`. `resize_model.py` prints the exact
trainable count at `PATCH_DIM = PATCH_SIZE × N_INPUT_FEATURES = 24`; the scalar
buffer `spread_tie_beta` is excluded.

No accuracy, speed or memory figures are listed: none is measured and no
checkpoint is published. `metrics/` scores a local checkpoint; `compare.py`
tabulates cost and accuracy across a populated `models/` tree.


## Scoring rules and protocols

`metrics/` scores a checkpoint outside training and reports numbers only.

```bash
bash metrics/rebuild_all.sh
```

Every record names one of two bases:

- **Median line**: the point forecast; used for all comparison with published
  work.
- **Band**: scores `clip(true, q₂₅, q₇₅)`, zero inside the band; band geometry,
  not point accuracy.

`metrics/scoring.py` scores the fan in mg/dL: CRPS, Winkler score, coverage
with sharpness, joint whole-horizon coverage (vs per-step marginal), and an
alarm curve (detection rate, false alarms per day, median lead minutes).

Binned on `d = 1..4` (30 / 60 / 90 / 120 minutes). The pooled figure averages
over horizons and is labelled not comparable.

`metrics/protocols.py` fixes the comparison protocol; each window gives one
patch per `d`:

| Protocol | Withheld | Baseline |
| --- | --- | --- |
| forecast | the trailing `PREDICTION_PATCHES` patches | persistence |

```bash
python metrics/protocols.py    # the forecast protocol's d axis and thresholds
```

## Other tools

```bash
python calibrate_conformal.py --checkpoint checkpoints/polyphemus_best.pt
python model_health.py --data 128
python validate.py checkpoints/polyphemus_best.pt [--backup record.t1dmbak]
python sim_dose_reference.py --rows 240 --workers 8
python make_figures.py && python make_card.py
```

- **`calibrate_conformal.py`**: fits a per-step, per-quantile additive band
  correction on a disjoint partition and stores it in the checkpoint. Median
  fixed, fan monotone; re-fit per target distribution. Region-binned
  (`mondrian.py`) on where the median is heading, since hypo- and hyper-bound
  fans have residuals a pooled offset gets wrong both ways. The bin edge is
  inside the euglycemic band so alarm-deciding windows are not split across
  fits. A bin too small for its extreme order statistic uses the marginal
  correction and records it.
- **`model_health.py`**: audits each architecture knob and the context for
  over-provisioning or saturation and prints the implied `resize_model.py`
  command. `--data N` scores, as pinball change on the same cached windows,
  heads/sublayers/blocks by ablation, context by truncation, widths by a
  keep-top-k ladder.
- **`sim_dose_reference.py`**: at 240 cache-row boundaries, deep-copies the
  simulator, turns behaviour off, injects one arm against an undosed twin with
  identical noise, and divides the 120-minute difference by the dose's logged
  in-horizon curve mass (as the validation probe does). Writes
  `sim_dose_reference.json`, the source of every `ref` and roughness target in
  the validation table (`ref unknown` without it). Checked in; regenerated after
  any polyphemus-sim change.
- **`validate.py`**: prints the validation table for one checkpoint at its own
  architecture, policy and statistics. Default: the checkpoint seed's validation
  patients, live or from `--cache-path`. `--backup`: the trailing `--test-days`
  of a polyphemus-android backup (what `polyphemus_converter.py` holds out); no
  window crosses a missing reading.


## Simulator cache

The simulator is a Python loop that starves a fast GPU, so training reads a
pre-built pool. None ships here; build it with `polyphemus-sim/cache_simulator.py`.
polyphemus-sim's published pools use earlier geometries, which `data.py`
rejects.

```bash
python polyphemus_sim/cache_simulator.py --out-dir simulator_cache --pool-size 1000000
python train.py --cache-path simulator_cache --total-steps 100000

# curves plus point events in one pool; either layout trains from it
python polyphemus_sim/cache_simulator.py --out-dir simulator_cache --pool-size 1000000 --events
python train.py --inputs events --cache-path simulator_cache --total-steps 100000
```

- `--events` appends event channels and fits `normalization_stats_events.json`
  beside `normalization_stats.json`; the event layout therefore needs
  `--cache-path`.
- **Row**: 2016 context steps (7 days) after a 48 h warm-up and a random offset
  placing the boundary on a uniform hour, then four paired 24-step
  behaviour-off tails: none, bolus, carbs, both. A sample takes one arm, so its
  horizon doses and truth match. Other geometries are rejected at load.
- `--hypo-oversample` weights toward hypoglycemia, judged on context only.
  `--tail-reject-below` re-draws a row whose tail dips below it in any arm
  (`SPEC/cache.md` §5).
- Each pool has a `DATASET.md` and a `normalization_stats.json` fitted over
  context and all four tails.
- **Storage**: chunked blosc2 per channel, byte-shuffle + zstd (shuffle
  separates mantissa from exponent bytes). On a million-row balanced pool:
  1.3–1.7× on dense channels, 27–539× on near-constant ones (hour-of-day 309×,
  day index 539×), about 2.4× overall.
- **Sampling**: 4 arms × 169 context widths = 676 windows per row. At 10⁶ rows,
  100,000 steps at batch 512 draw each row about 64 times over about 61 windows;
  about 4.5% of draws repeat a (row, window) pair, each with its own mask.
- **Load checks**: `meta.json` format, channels, tail geometry and arm order,
  warmup, `dt`, uniform-sample probability, and each channel's shape must match
  the runtime config. `params` (generation settings such as hypo oversampling)
  is not checked.


## Real-world data: MetaboNet

`finetune_data.py` merges MetaboNet's `train.parquet` and `test.parquet` (plus
the DiaData archive unless skipped) into one cache holding both layouts and both
statistics files. Needs `pyarrow` and `pandas`.

```bash
# <dir> holds train.parquet, test.parquet and, for DiaData, archive.zip
python finetune_data.py build --metabonet-dir <dir> --out <dir>/cache [--skip-diadata]
python finetune_data.py fit-stats --cache <dir>/cache      # refit the statistics only
```

`finetune.py` trains on the train period and validates on test-period windows,
printing DTS zone-A share, RMSE and MARD at 30/60/90/120 minutes, pooled and per
sub-dataset. It keeps the checkpoint with the highest mean zone-A share.

```bash
# fine-tune a pretrained checkpoint: architecture, statistics and layout come from it
python finetune.py --checkpoint checkpoints/polyphemus_best.pt --cache <dir>/cache

# train from random initialisation: architecture from config.py, statistics from the cache
python finetune.py --inputs events --cache <dir>/cache --out-dir checkpoints_scratch \
    --total-steps 20000 --warmup-steps 1000

python finetune.py --cache <dir>/cache --train-dataset Loop,IOBP2 --test-dataset ReplaceBG

python finetune.py --cache <dir>/cache --iobp2-like
```

- Learning rates: `config.py`'s from-scratch values; ten times lower with
  `--checkpoint`.
- `--inputs` must match the checkpoint's layout.
- `--no-carbs` blanks carbohydrate input.
- `--iobp2-like` uses the closed-loop sources that log no carbohydrate.

`polyphemus_converter.py` turns a polyphemus-android `.t1dmbak` backup into the
same cache format (curves, events, both statistics), holding out the trailing
`--test-days`.

```bash
python polyphemus_converter.py record.t1dmbak        # -> datasets/polyphemus/record
python finetune.py --cache datasets/polyphemus/record --inputs events --blind \
    --out-dir checkpoints_phone
```

`export_submission.py` writes the leaderboard's `predictions.parquet` and scores
it. The forecast zone opens one step after `date`, so `pred_30` is the reading
30 minutes later.

```bash
python export_submission.py --checkpoint checkpoints_finetune/finetune_best.pt \
    --template template.parquet --cache <dir>/cache --out predictions.parquet --fill ladder

# test.parquet as its own template, thinned, scored per sub-dataset
python export_submission.py --checkpoint <ckpt> --template <dir>/test.parquet --every 400 \
    --cache <dir>/cache --out predictions.parquet --fill ladder --by-source
```

| Flag | Effect |
| --- | --- |
| `--fill none` | a horizon short of full row coverage is written all-null |
| `--fill ladder` | unpredictable rows take the last reading, then the subject median, then 120 mg/dL |
| `--future-doses zero` | blanks doses over the forecast zone; strictly causal |
| `--every N` | keeps every Nth template row; for scoring, not for a file to submit |
| `--truth PATH` | scores against it; defaults to `test.parquet` beside `--cache`, skipped when absent |

A `blind` checkpoint withholds doses on every masked patch, as in training.

`score_submission.py` scores any predictions file: median-line DTS zone-A
share, RMSE and MARD per horizon, over rows with a measured truth (CGM reading
nearest `date` + horizon, within half a step).

```bash
python score_submission.py predictions.parquet --truth <dir>/test.parquet --by-source
```

## Resizing the model

`resize_model.py` rewrites `config.py` from flags; with none it prints the
current architecture and parameter count.

```bash
python resize_model.py                                       # inspect
python resize_model.py --d-model 192 --heads 3               # head_dim 64
python resize_model.py --layers 12
python resize_model.py --d-model 256 --heads 4 --report-only  # preview only
```

It counts parameters on the `meta` device and prints a before → after diff. It
refuses to write unless `HEAD_DIM ∈ {16, 32, 64, 128}` (so attention uses a
fused kernel, not a full T×T matrix) and a whole number of patches tiles the
hour.


## Exporting for on-device inference

`exporters/` writes a runtime artifact plus a descriptor. Forward, checkpoint
loading and descriptor emission are shared; each engine owns its lowering.

| Engine | Module | Emits |
| --- | --- | --- |
| ExecuTorch XNNPACK (CPU fp32) | `exporters.executorch_xnnpack` | `.xnnpack.pte` + descriptor |
| LiteRT (NPU path) | `exporters.litert_npu --fp16` | `.tflite` + descriptor |
| ExecuTorch Vulkan (GPU) | `exporters.executorch_vulkan --write-pte --fp16` | `.vulkan.pte` + descriptor |

- Run as modules from the repo root, with `--checkpoint`, `--model-id`,
  `--out-dir`.
- Each checks its artifact on host against the eager forward and exits non-zero
  past tolerance; the artifact stays on disk either way.
- CPU fp32 is the reference. XNNPACK and LiteRT check the lowered artifact. Pip
  ExecuTorch has no Vulkan backend, so Vulkan is checked via a portable-CPU
  lowering and its GPU numerics are gated on-device against fp32; it also reports delegated
  vs CPU-fallback graph share.

`./deploy_model.sh <checkpoint> [model-id]` runs the XNNPACK export and pushes
artifact, head file and descriptor to an attached polyphemus-android phone over
`adb`. `config` binds the layout at import, so exports run with
`POLYPHEMUS_INPUT_LAYOUT` set to the checkpoint's layout, which
`deploy_model.sh` reads from the checkpoint. The descriptor's `inputs` block
gives the layout, masked-channel policy and each channel's transform
(`kovatchev`, `log1p`, or `log_ratio` with its `ref`) in feature order.

The graph:

- runs one fixed sequence length; `--seq-len` exports a shorter, cheaper window;
- takes the patches and an additive float attention mask built outside it
  (horizon and flagged gaps masked);
- reads the head from the last `PREDICTION_PATCHES` rows and is cut at the raw
  head output;
- also emits every patch's trunk hidden state, so with the head weights written
  beside it a consumer can rebuild step states and re-run or adapt the head
  without re-exporting;
- leaves anchor, softplus and floor, inverse transform and quantile assembly
  outside; the descriptor (`schema_version` 2) is the sole contract for them;
- refuses a checkpoint not stamped `risk-v7`.

Contract:
[polyphemus-common/SPEC/inference.md](https://github.com/0xdeadf1sh/polyphemus-common/blob/main/SPEC/inference.md).
**An artifact and its descriptor are one unit**: a mismatched descriptor decodes
risk space with the wrong constants, undetectably.

| File | Venv | For | Pins |
| --- | --- | --- | --- |
| `requirements.txt` | training | training, evaluation, GUI, tests | `torch>=2.4`, Python 3.10+ |
| `requirements-export.txt` | `.venv-export` | `exporters/`, `deploy_model.sh` | `executorch` 1.3.1 (the consuming runtime's; needs `torch>=2.12`, wheels for CPython 3.10–3.13 only) with matching `torch`, `torchao`, `numpy`, `blosc2` |
| `requirements-zoo.txt` | `.venv-zoo` | `zoo/` | training set + `chronos-forecasting`, `timesfm` (with JAX, for covariate regression), `timestral` (GitHub, pinned commit) |

Training and export bounds conflict, so neither file lists the other's
packages. LiteRT adds `litert-torch`, unpinned. `zoo/foundation.py` registers
Chronos-2, TimesFM 2.5 and the four Timestral sizes only where they import, so
under `venv` the zoo lists none.

```bash
python3.11 -m venv .venv-export
.venv-export/bin/pip install -r requirements-export.txt

python3.14 -m venv .venv-zoo
.venv-zoo/bin/pip install -r requirements-zoo.txt
```


## Interactive GUI

```bash
python gui.py --seed 42
python gui.py --checkpoint checkpoints/polyphemus_best.pt --seed 42
```

A pygame viewer for one patient at a time: median and quantile envelope, a
draggable cursor, and a curve editor for painting meals and boluses into the
horizon. Predictions run on a background thread; `--no-model` uses random
weights.

- No `--checkpoint`: uses the one capacity under `models/` matching the live
  `config.py`, the only one that could load.
- Context runs to `MAX_CONTEXT_PATCHES`; `--context-hours` shortens it, and
  below `MIN_CONTEXT_PATCHES` is refused as out of distribution.
- Forecasts the trailing horizon only; no masking tool.
- Shows `masked_channel_policy`; a blind checkpoint gets the no-dose horizon fill
  and dose painting is disabled.
- The viewport is only a view; every patch feeds the forward.

| Key | Action |
| --- | --- |
| `F` / `G` / `N` / `V` | roll one horizon / step simulator / new patient / score vs simulator |
| scroll, arrows, middle/right-drag | zoom, pan (`Shift`+arrow: one screen) |
| `R` | back to the trailing 24 h opening view |
| `T` | explanation strip |
| `[` `]` | attention row: single layers or composed |
| `,` `.` | which roll's forward is explained |

**Explanation strip.** Heat rows on the chart's time axis.

- Attention: rollout across layers, log scale in multiples of an even share (a
  linear ramp blacks out most of the window). Rollout's residual term piles mass
  on the query's own patches, more in shallow stacks; single layers lack it.
- Rolls: only roll 0 reads a fully observed context; later rolls partly read
  model output.
- Channel rows are gradient, since attention sees only mixed patch tokens:
  signed `grad ⊙ input`, red raises the forecast, blue lowers it, one scale for
  all three channels, shares at the right. The BG row includes the anchor's term
  at its source cell. Horizon cells show "withheld": feat 0 is a literal 0.0
  there, so the product is zero whatever the gradient, though the model still
  conditions via the bit.
- Maps compute with the forecast when the strip is open, or from the on-screen
  forecast when opened later; switching roll needs no re-forecast; a new dose or
  context does.
- Ink scales to on-screen patches; percentages are over the whole window.


## Installation

Python 3.10 or newer.

```bash
git clone https://github.com/0xdeadf1sh/polyphemus-sim ../polyphemus-sim
ln -s ../polyphemus-sim polyphemus_sim
pip install -r requirements.txt
```

The `polyphemus_sim` symlink is required for training, inference, evaluation and
export: `model.py` and `utils.py` read the physical glucose bounds from it. Only
the exported artifact and descriptor are self-contained.

Core: `torch`, `numpy`, `blosc2`; figures and GUI add `matplotlib`, `pygame`;
tests add `pytest`. No patient data is bundled or read.


## Quick start

```bash
# normalization statistics (writes normalization_stats.json)
python normalization.py

# train on simulator data
python train.py --master-seed 42 --total-steps 100000

# smoke-test a checkpoint against a fresh simulator patient
python inference.py --checkpoint checkpoints/polyphemus_best.pt --use-ema
```


## Testing

```bash
python -m pytest tests/ -v
```


## Documentation

- [ARCHITECTURE.md](../ARCHITECTURE.md) — full model, loss and training
  specification.
- [docs/INFERENCE.md](INFERENCE.md) — where each inference concern lives here;
  points at the suite-wide specification.
- [docs/COMPARISON.md](COMPARISON.md) — per-capacity checkpoint layout and
  cross-model comparison.

`metrics/rebuild_all.sh` writes its report beside its generated JSON and
figures; not checked in. The figures in this README come from
`python make_readme_figures.py` (needs a checkpoint for the forecast panel;
`--skip-forecast` for diagrams only).


## References

**Risk space and clinical accuracy**

- Kovatchev, B. P., Cox, D. J., Gonder-Frederick, L. A., and Clarke, W.
  *Symmetrization of the blood glucose measurement scale and its applications.*
  Diabetes Care 20(11), 1655–1658 (1997). doi:10.2337/diacare.20.11.1655 — the
  risk transform.
- Kovatchev, B. P., Gonder-Frederick, L. A., Cox, D. J., and Clarke, W. L.
  *Evaluating the accuracy of continuous glucose-monitoring sensors:
  continuous glucose-error grid analysis illustrated by TheraSense Freestyle
  Navigator data.* Diabetes Care 27(8), 1922–1928 (2004).
  doi:10.2337/diacare.27.8.1922 — CG-EGA, adapted to prediction after
  [dotXem/CG-EGA](https://github.com/dotXem/CG-EGA).
- Clarke, W. L., Cox, D., Gonder-Frederick, L. A., Carter, W., and Pohl, S. L.
  *Evaluating clinical accuracy of systems for self-monitoring of blood
  glucose.* Diabetes Care 10(5), 622–628 (1987). doi:10.2337/diacare.10.5.622 —
  Clarke Error Grid.
- Klonoff, D. C., Freckmann, G., Pleus, S., Kovatchev, B. P., Kerr, D., et al.
  *The Diabetes Technology Society Error Grid and Trend Accuracy Matrix for
  Glucose Monitors.* Journal of Diabetes Science and Technology 18(6),
  1346–1361 (2024). doi:10.1177/19322968241275701 — DTS Error Grid (public
  domain): five risk-function contours fitted to the Surveillance Error Grid.
  Defined for simultaneous monitor and reference; scoring a forecast against
  truth at its horizon is the same substitution made for Clarke, and not one the
  source sanctions.
- Sivananthan, S., Naumova, V., Dalla Man, C., Facchinetti, A., Renard, E.,
  Cobelli, C., and Pereverzyev, S. V. *Assessment of blood glucose predictors:
  the prediction-error grid analysis.* Diabetes Technology & Therapeutics 13(8),
  787–796 (2011). doi:10.1089/dia.2011.0033 — PRED-EGA, for predictors. Not
  implemented.

**Objective**

- Le Guen, V., and Thome, N. *Shape and Time Distortion Loss for Training Deep
  Time Series Forecasting Models.* NeurIPS 2019. arXiv:1909.09020 — DILATE.
- Cuturi, M., and Blondel, M. *Soft-DTW: a Differentiable Loss Function for
  Time-Series.* ICML 2017. arXiv:1703.01541.
- Blondel, M., Mensch, A., and Vert, J.-P. *Differentiable Divergences Between
  Time Series.* AISTATS 2021. arXiv:2010.08354 — soft-DTW divergence, zero at a
  perfect match.
- Kendall, A., Gal, Y., and Cipolla, R. *Multi-Task Learning Using Uncertainty
  to Weigh Losses for Scene Geometry and Semantics.* CVPR 2018.
  arXiv:1705.07115 — learned loss weighting.
- Koenker, R., and Bassett, G. *Regression Quantiles.* Econometrica 46(1),
  33–50 (1978). doi:10.2307/1913643 — pinball loss.

**Architecture and optimisation**

- Nie, Y., Nguyen, N. H., Sinthong, P., and Kalagnanam, J. *A Time Series is
  Worth 64 Words: Long-term Forecasting with Transformers.* ICLR 2023.
  arXiv:2211.14730 — patch tokens.
- Su, J., Lu, Y., Pan, S., Murtadha, A., Wen, B., and Liu, Y. *RoFormer:
  Enhanced Transformer with Rotary Position Embedding.* Neurocomputing 568
  (2024). arXiv:2104.09864 — RoPE.
- Shazeer, N. *GLU Variants Improve Transformer.* arXiv:2002.05202 (2020) —
  SwiGLU.
- Zhang, B., and Sennrich, R. *Root Mean Square Layer Normalization.* NeurIPS
  2019. arXiv:1910.07467 — RMSNorm.
- Dehghani, M., Djolonga, J., Mustafa, B., et al. *Scaling Vision Transformers
  to 22 Billion Parameters.* ICML 2023. arXiv:2302.05442 — QK-normalisation.
- Jordan, K., Jin, Y., Boza, V., You, J., Cesista, F., Newhouse, L., and
  Bernstein, J. *Muon: An optimizer for hidden layers in neural networks.*
  (2024). <https://kellerjordan.github.io/posts/muon/>
- Defazio, A. *Why Gradients Rapidly Increase Near the End of Training.*
  arXiv:2506.02285 (2025) — AdamC.
- Loshchilov, I., and Hutter, F. *Decoupled Weight Decay Regularization.* ICLR
  2019. arXiv:1711.05101 — AdamW.
- Abnar, S., and Zuidema, W. *Quantifying Attention Flow in Transformers.* ACL
  2020. arXiv:2005.00928 — attention rollout (GUI strip).

**Calibration**

- Vovk, V., Gammerman, A., and Shafer, G. *Algorithmic Learning in a Random
  World.* Springer (2005) — conformal prediction.
- Romano, Y., Patterson, E., and Candès, E. J. *Conformalized Quantile
  Regression.* NeurIPS 2019. arXiv:1905.03222 — the split-conformal band
  recalibration used here.


## Related projects

- **[polyphemus-sim](https://github.com/0xdeadf1sh/polyphemus-sim)** — the
  simulator behind the pretraining corpus.
- **[polyphemus-android](https://github.com/0xdeadf1sh/polyphemus-android)** — runs
  the exported artifact on-device against a live CGM feed.
- **[polyphemus-common](https://github.com/0xdeadf1sh/polyphemus-common)** — the
  shared specification the three projects are built against.


## License

Copyright 2026 0xdeadf1sh. MIT License — see [LICENSE](../LICENSE).

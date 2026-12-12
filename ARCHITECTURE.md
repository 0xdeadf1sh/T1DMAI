# polyphemus-ai architecture

> [!CAUTION]
> Research use only: not a medical device, not clinically validated, and never to be used for
> treatment or insulin-dosing decisions.

The model and its training: tensors, blocks, heads, loss, optimiser, validation.

Not the inference contract. Checkpoint loading and decode to mg/dL (the three
spaces, Kovatchev constants, quantile-assembly algebra, decode recipe) are
specified suite-wide in
[`polyphemus-common/SPEC/inference.md`](https://github.com/0xdeadf1sh/polyphemus-common),
which is authoritative; [`docs/INFERENCE.md`](docs/INFERENCE.md) maps it onto this
repository.

Every numeric dimension lives in `config.py`. Formulas here survive a
`resize_model.py` resize; literal values do not.


## Overview

An encoder-only transformer over patches of CGM glucose, carbohydrate appearance
and insulin action. A window is a **context** of observed patches, then a
**horizon** of `PREDICTION_HORIZON_HOURS` whose glucose is withheld while the dose
channels keep their true or announced values. Output: `N_QUANTILES` glucose
quantiles per 5-minute horizon step.

- The withheld patches are always the window's last `PREDICTION_PATCHES` — in
  training, validation and inference.
- One model for every hour of the day. No day/night split, no per-patient
  parameter.

Everything runs in **Kovatchev risk space**: input, output, target and loss. Only
reporting converts to mg/dL. The transform makes a 20 mg/dL miss cost about four
times as much at 60 mg/dL as at 300. That is the model's entire hypoglycemia bias;
no loss term mentions hypoglycemia and nothing is focally reweighted.

The constants are re-anchored so `f(40) = −√10` and `f(400) = +√10`; these are not
the clamp. `SPEC/invariants.md` §4 governs both and separates this *model* risk
space from the simulator's *clinical* LBGI/HBGI space.


## Dimensions

`resize_model.py` rewrites the settable constants and recomputes the parameter
count. It refuses unless `HEAD_DIM = D_MODEL // N_HEADS` is in `{16, 32, 64, 128}`
(else `scaled_dot_product_attention` falls back to the math kernel and
materialises `T × T`) and `PATCH_SIZE` divides 12 (whole patches tile the hour).

| Constant | Set by | Meaning |
| --- | --- | --- |
| `D_MODEL` | `--d-model` | Residual-stream width |
| `N_LAYERS` | `--layers` | Transformer blocks |
| `N_HEADS` | `--heads` | Attention heads; `HEAD_DIM = D_MODEL // N_HEADS` |
| `FFN_DIM` | `--ffn-mult k` | `k × D_MODEL`, SwiGLU inner width |
| `BG_HEAD_HIDDEN` | `--bg-head-hidden-mult k` | `k × D_MODEL`, glucose-head hidden width |
| `PATCH_SIZE` | `--patch-size` | Timesteps per patch; `PATCH_SIZE × 5 min` is the patch span |
| `MIN_CONTEXT_PATCHES` | `--min-context-patches` | Shortest sampled context |
| `MAX_CONTEXT_PATCHES` | `--max-context-patches` | Longest context, and the left-pad ceiling |

Derived:

| Constant | Definition |
| --- | --- |
| `N_INPUT_FEATURES` | 4 — `[bg_absolute, carb_intake, insulin_combined, bg_masked]`; the first three are normalized signals |
| `PATCH_DIM` | `PATCH_SIZE × N_INPUT_FEATURES` |
| `PREDICTION_PATCHES` | `PREDICTION_HORIZON_HOURS × 60 / (PATCH_SIZE × 5)` |
| `MAX_SEQ_LEN` | `MAX_CONTEXT_PATCHES + PREDICTION_PATCHES` |
| `N_QUANTILES` | `len(QUANTILE_LEVELS)`; levels and ascending order fixed by `SPEC/invariants.md` §6 |
| `N_SPREADS` | 3 per side; the head emits `1 + 2·N_SPREADS` values per step |

Released defaults: 30-minute patches, 48–336 context patches (24–168 h), 4 horizon
patches (2 h). The floor is far above every autocorrelation length in
`polyphemus-sim/diff/README.md` §0.5, covers a full basal cycle, and leaves ample
context for the 8-hour nocturnal roll.


## The forecast objective

A window is `T = n_ctx + PREDICTION_PATCHES ≤ MAX_SEQ_LEN` patches. Training draws
`n_ctx` uniformly in `[MIN_CONTEXT_PATCHES, MAX_CONTEXT_PATCHES]` per sample.

`data.mask_horizon` zeroes glucose and sets `bg_masked` on the last
`PREDICTION_PATCHES` patches; under the blind policy the dose features also take
the zero-dose fill. The collate left-pads, so the horizon is every batch row's
trailing slice and the head reads it by slice. No span sampler, padded head slot or
validity flag.

`d = 1..PREDICTION_PATCHES` is the horizon patch number and the bin axis of every
fan metric. Each window gives one patch per `d`; the 30 / 60 / 90 / 120-minute
columns are `d = 1..4`.

### CGM gaps in the context

`bg_masked` also marks a context patch with unmeasured glucose (a real-data sensor
gap). A gap withholds its glucose, keeps its logged doses under either policy, is
blocked from visible rows, and has no head row. The mask comes from the bit, not
position, so gaps and horizon share one rule. The last context patch is never a
gap — the anchor is read off it — and `inference._assert_mask_announced` refuses a
window that flags it. Simulator windows have no gaps.


## Inputs

Four features per 5-minute step: three signals and one bit. No time-of-day
features.

| Feature | Units | Transform before the model |
| --- | --- | --- |
| `bg_absolute` | mg/dL | Clamp to `[BG_CLAMP_MIN, BG_CLAMP_MAX]`, Kovatchev `f`, z-score |
| `carb_intake` | g / step | Floor at 0, `log1p`, z-score |
| `insulin_combined` | U / step | Floor at 0, `log1p`, z-score |
| `bg_masked` | bit, one value per patch | None |

- `log1p` is near-linear at zero: the dense basal baseline passes almost unchanged;
  rare meal and bolus spikes are compressed out of the channel std.
- `normalization.py` holds the membership sets `RISK_SPACE_CHANNELS` (glucose) and
  `SPARSE_LOG1P_CHANNELS` (doses). Every forward and inverse transform consults
  them, keeping the pipeline invertible. `bg_masked` is in neither, so
  `CHANNEL_NAMES` has three entries and `N_INPUT_FEATURES` is four.
- Carbohydrate is the patient's guessed grams at their guessed glycaemic index;
  insulin is the injected dose before the site-quality factor. What drives the
  simulated glucose is held back (`SPEC/cache.md` §4).
- All signals are **raw post-noise**; nothing is smoothed. The same raw glucose is
  input, target and anchor, so a live CGM stream needs no on-device filter.
- Insulin sensitivity and hepatic glucose output stay in the cache, unseen by the
  model: a real CGM cannot observe them.
- The dose channels are **rates** — grams entering the blood, units acting — per
  5-minute step. Pretraining takes them from the simulator.
  `metrics/core/features.py` converts bare logged amounts with population-mean
  kernels; `Segment.carb_curve` / `Segment.insulin_curve` supply resolved series
  and bypass the kernels. The table's transforms apply either way.

### The index map

Features are step-major: feature `f` is `[:, f::N_INPUT_FEATURES]`. On a
**masked** patch, `bg_absolute` is **zeroed**, `bg_masked` is 1.0 in all
`PATCH_SIZE` columns of feat 3, and the dose features **still carry the
appearance and action curves per step** (not instants, not a delivery schedule —
`SPEC/invariants.md` §5): simulator values in training, the caller's announcement
at inference.

The masked set is **announced, not inferred**. `z = 0` in a withheld slot decodes
to an ordinary reading, so feat 3 is the only marker. `data._pad_and_mask` and
`inference._assert_mask_announced` each assert the bit is constant per patch and
set on every horizon patch, and build the attention mask from it.

The model is always conditioned on a declared plan; what-if forecasting is just
other values in the dose slots. `config.CHANNEL_TO_FEAT` is the single map from an
announceable channel to its input slot, read by both the data pipeline and the
inference override path.

### The anchor

One mg/dL anchor per window, shape `(B,)`: the last step of the last context patch
(`data.anchor_step`). `assemble_quantiles` anchors every horizon median at
`f(anchor_bg)`. `data._build_sample` reads it from the raw mg/dL trajectory;
inference and export rebuild it with `utils.last_bg_mgdl_from_context` (un-z-score,
inverse risk), equal to a sub-ulp round-trip. Only a visible cell may be indexed:
a masked feat 0 decodes to a plausible glucose, so a wrong index fails silently.


## Encoder

**Patch embedding.** One token per `PATCH_SIZE` steps via
`Linear(PATCH_DIM, D_MODEL)` with bias; the bias lets the projection use
`bg_masked` to tell a masked zero from a reading. No patient embedding or
argument.

**Position.** RoPE on Q and K, base `ROPE_BASE`. Tables depend only on length and
head dim, so they are built once per forward and shared. No other distance bias.

**Block.** Pre-norm, two residual writes, so output projections initialise at
`base_std / sqrt(2 · N_LAYERS)`.

```
x = x + TemporalSelfAttention(RMSNorm(x))
x = x + SwiGLU(RMSNorm(x))
```

- Multi-head attention with per-head RMSNorm on Q and K before RoPE, bounding
  logits and preventing gradient spikes in a deep stack.
- SwiGLU `(SiLU(x W1) ⊙ x W3) W2`, no biases.
- RMSNorm `x / sqrt(mean(x²) + 1e-6) · gamma`, no bias, no mean subtraction.
- fp32 throughout. A final RMSNorm follows the last block.

### Attention mask

| | to visible | to masked |
| --- | --- | --- |
| **from visible** | attend | **blocked** |
| **from masked** | attend | attend |

Masked = horizon or context gap. Horizon patches decode jointly, attending both
ways. The blocked region prevents a future leak into the evidence.

Contexts are left-padded to the batch maximum, not `MAX_SEQ_LEN`. Padding rows and
columns are blocked, then the diagonal is forced True everywhere so no softmax is
fully masked. Padding outputs are never read.

`utils.create_attention_mask_from_visible` builds it in four load-bearing lines
with no memo: context length and gaps vary per sample with no cheap key, so a memo
would silently reuse another sample's mask. It reaches
`scaled_dot_product_attention` as **bool** (True = attend). `T1DMAI.forward` adds
the head axis to a `(B, T, T)` mask; right-aligned broadcasting would otherwise
map batch onto heads. Nothing additive is materialised per layer.

The fused kernel returns no weights. `TemporalSelfAttention.attn_sink` is a
diagnostic tap, `None` except on the attribution path; armed, it collects
`model.attention_weights(q, k, attn_mask)` — the same softmax from the same
post-QK-norm, post-RoPE `q`, `k` — as one `(B, H, T, T)` per layer per forward.
The branch is static and value-neutral; training and export never see it.


## Heads

Both heads slice the final-normed states of the trailing `PREDICTION_PATCHES` rows
(row `p` = horizon patch `p`, by left-padding). The time probe reads the `P`
states directly; the glucose head reads per-step states interpolated from them and
the last context patch.

### Blood-glucose quantile head

SiLU MLP `Linear(D_MODEL, BG_HEAD_HIDDEN) → SiLU → Linear → SiLU →
Linear(BG_HEAD_HIDDEN, 1 + 2·N_SPREADS)`, once per 5-minute step. Columns: median
offset, then `2 · N_SPREADS` spreads — a frozen layout that is also the export's
graph cut.

```
H        = step_states(x)                          # (B, P, S, D_MODEL)
head_raw = bg_head(H)                              # (B, P, S, C)
```

**Step states.** Nodes are `x[:, T-P-1:]` (last context patch plus `P` horizon
patches). `utils.step_states` gives each step a weighted sum of the `P + 1` nodes,
weights `model.step_weight`: a free `(P·PATCH_SIZE) × (P + 1)` parameter, no
row-sum or sign constraint. Init is `utils.forecast_step_weights()`, the uniform
cubic B-spline with a left neighbour and no right one
(`bspline_step_weights(P, True, False)`), using no RNG. At init every seam is
interior to the spline, so no jump in value or slope. `training_log.csv` logs the
Frobenius distance from the spline (`step_w_drift`) and the largest row-sum
departure from 1 (`step_w_rowsum_dev`). The head has no position input.

The last layer initialises at `std = BG_HEAD_INIT_SCALE`, so step 0 forecasts flat
persistence at the anchor.

### Quantile assembly

`utils.assemble_quantiles` builds the ascending fan for training, `predict` and
`predict_rolling` alike. Algebra: `SPEC/inference.md` §8.1. Design reasons:

- **Pointwise median, horizon-tied spreads.** Each median is its own delta plus the
  anchor. Each spread level is its horizon mean, scaled per step by `1 + β·|Δm|`
  (`Δm` detached). The band follows the median's shape (a bolus drop moves the
  edges too); pinball, which blurs shape under timing uncertainty, sets only width.
- **Learned growth from the origin.** A horizon mean alone is too wide early and
  too narrow late. `utils.spread_growth_table` gives `g`, one positive factor per
  step and level, mean 1 per level, shared by all windows. `model.spread_growth`
  holds `(P + 1) × 6` raw knots, one per patch boundary;
  `g = √d · lerp(softplus(knots))`, `d` steps from origin, normalised per level.
  Knots start at multiplier 1, i.e. the random-walk profile `√d / mean √d`.
  Glucose error grows faster than `√d` in the first hour and saturates later, so
  fixed `√d` over 8 h is too narrow mid-horizon and too wide at the end. Pinball
  still cannot shape one window's band: each window sets one width per level.
- **Anchored, not integrated.** Median = `f(anchor_bg)` + offset, so no
  accumulation across patches. Continuity comes from the spline.
- **Monotone by construction.** Each spread goes through softplus, a floor of
  `BG_QUANTILE_SPREAD_MIN`, then accumulates outward. The fan is strictly ordered
  with a minimum gap; `q_tau[..., i]` matches `QUANTILE_LEVELS[i]`.

`carry_spread` seeds the accumulation per level: six risk-space offsets in column
layout `[.75 .9 .95 | .25 .1 .05]`, default zero, passed by no runtime caller.
`predict_rolling` keeps its own per-level spread and applies the same shift to the
returned fan, composing in quadrature, `hypot(carry, native)` (independent
increments add variances). Each level resumes at the width it reached; over `n`
rolls the envelope grows like `√n`, not `n`, and never resets. A single carry
shared by all levels would re-seed each from the outermost and collapse the fan
into one wide band after the first seam.

### Time-of-day probe

SiLU MLP, 2 layers. Classifies each horizon patch's hour into
`TIME_PROBE_N_BINS = 12` circular two-hour bins, at any horizon
(`polyphemus-common/SPEC/invariants.md` §6). Runs on every horizon patch, no
pooling, no clock input.

- **Loss**: cross-entropy against a wrapped-Gaussian soft label of width
  `TIME_PROBE_LABEL_SMOOTH_BINS`; row `p`'s target is `slot_hour[:, p]`.
- **Cross-window coupling**: `data.py` ships window `k + 1`, the same trajectory
  one horizon later, teacher-forced, same context length. A penalty in the
  `(cos, sin)` plane (stable across midnight) ties the two origin phases to exactly
  one horizon apart. Cache rows end at the tail, so there the pair shifts one
  horizon BACKWARD; the advance is signed. No within-window term: one forward
  already makes the patches consistent.
- **Gradient**: `TIME_PROBE_DETACH = False` (released) lets it reach the trunk,
  pushing the glucose head's inputs to encode circadian phase. It never feeds
  `q_tau` or `median`, and `L_tod` never enters validation loss or selection.
- **Decode**: softmax, resultant vector; angle = hour, length = confidence
  `R ∈ [0, 1]`. Circular geometry lives in `utils` (decode in torch, clock-face
  wedges in numpy), shared by the pygame and matplotlib renderers.
- `TIME_PROBE_ENABLED = False` leaves it unbuilt; the forward is bit-identical to
  a model without it.


## Loss

`risk_loss.risk_total_loss(q_tau, median, true_bg_mgdl, weighting)`; `q_tau` is
`(B, P, S, Q)`, `median` and target `(B, P, S)`. The target enters risk space once
and all terms share it. Every horizon step is supervised.

```
L_Q   = mean over (patch, step, τ) of rho_τ(y_risk, q_tau),  rho_τ(a, b) = (a − b) · (τ − 1[a < b])
L_D   = DILATE_ALPHA · shape / H + (1 − DILATE_ALPHA) · TDI / H,   H = P·PATCH_SIZE
L_M   = mean over (patch, step) of (median − y_risk)²
L_DR  = (1 − MSE_ALPHA) · L_D + MSE_ALPHA · L_M
L_C   = mean over (window, t) of (m[t+1] − 2·m[t] + m[t−1])²
total = ½·exp(−2·log_σ_Q)·L_Q + log_σ_Q
      + ½·exp(−2·log_σ_D)·L_DR + log_σ_D
      + CURVATURE_LAMBDA · L_C
```

### Pinball

Calibrates each level to its coverage. τ = 0.5 stays as the pointwise level
anchor: pinball pins level, DILATE shapes trajectory.

### DILATE

On the median only, one call per batch, horizon flattened patch-major to
`(B, P·PATCH_SIZE)` so time is monotone. Inputs are uncentred, so the gradient has
a level component. Dividing by `H` makes `L_D` per-step, so its scale and
`DILATE_ALPHA`'s meaning hold at any horizon.

- **Shape**: soft-DTW divergence `sDTW(m, y) − ½ sDTW(m, m) − ½ sDTW(y, y)`. The
  self-terms make loss and gradient vanish at a perfect match; the target
  self-term is constant and detached.
- **TDI**: soft alignment contracted with `Ω[i,j] = ((i−j)/H)²`, which is the
  directional derivative of soft-DTW along `Ω`. Computed as a one-sided finite
  difference: one extra forward on the existing backward, no alignment matrix, no
  second-order autograd. Gradient exact to `O(DILATE_TDI_FD_EPS)`.
- Logged as `loss_D_shape` and `loss_D_tdi`.

`dilate.py` runs a batched anti-diagonal recursion with a max-subtracted
log-sum-exp softmin, in fp64, returning the caller's dtype. In fp32 the rounding of
the accumulated cost, divided by `γ` in the backward and by `DILATE_TDI_FD_EPS` in
the difference, exceeds the TDI gradient at an 8 h horizon. `DILATE_GAMMA` sets
softness, not overflow safety: one cell peaks at
`(f(BG_CLAMP_MAX) − f(BG_CLAMP_MIN))² = 239.25`, the softmin is fp32-safe down to
`γ = 1e-3`, and soft-DTW is 1-homogeneous in `(cost, γ)`. Smaller γ gives a harder
minimum and peakier gradient.

### MSE

Shares DILATE's Kendall-Gal slot. `MSE_ALPHA = 0` skips it; `MSE_ALPHA = 1` skips
soft-DTW and logs `loss_D` as zero. Default 0.5 for the whole run: soft-DTW is
strongly concave at the flat median an untrained model starts from (every
alignment costs the same, so any target-warping wiggle helps), and DILATE alone
worsens its own validation score once the median has shape.

### Curvature

Second difference over one window's patch-major horizon, across seams. Outside the
Kendall-Gal fusion, so its trade against `L_D` is the fixed `CURVATURE_LAMBDA`, not
the moving `log_σ_D`. `0` logs `loss_C` as zero; a positive value applies at any
`MSE_ALPHA`. Soft-DTW is warping-invariant and buys unphysiological texture
cheaply, most at the last steps; `L_C` prices it. Scale reference: the simulator's
noise-free `median_roughness` in `sim_dose_reference.json`, printed beside the
model's.

### Kendall-Gal weighting

The `+ log_σ` terms stop a weight collapsing to zero. Both init at
`KENDALL_LOGVAR_INIT`, clamp to `[-7, 7]`. They live on `KendallGalWeighting`, not
the model, so the EMA excludes them structurally. AdamW group with
`weight_decay = 0` (a log-variance must not decay to zero); saved under
`weighting_state_dict`. Gradient clipping covers model parameters only: a log-σ
gradient is `1 − e^{−2s}·L`, and a large early `L` inside the clip would shrink
every model gradient. The time-probe loss joins the backward separately.


## Optimisation

**Parameter split.**

- Muon: every `ndim ≥ 2` parameter, patch embedding included, except
  `step_weight` and `spread_growth`. Newton-Schulz orthogonalisation of the
  momentum equalises an anisotropic gradient spectrum; it only applies to
  matrices.
- AdamW: 1-D parameters (gains, biases), plus zero-decay groups for the
  Kendall-Gal scalars, `step_weight` and `spread_growth` (an interpolation map and
  a knot table: neither orthogonalisation nor decay fits).

**Schedule-aware weight decay.** A matrix feeding a normalization has its gradient
orthogonal to its weights, so decoupled decay settles at `∝ sqrt(2·λ / γ_t)`; as
cosine `γ_t → 0` this diverges and the gradient norm climbs late. AdamC (Defazio
2025) scales decay by `γ_t / γ_max`, the LR schedule ratio, so `_update_lr` sets
`weight_decay = base × ratio` each step; at peak LR it is bit-identical to plain
decay. Corrected Muon group: trunk matrices and head hidden layers. Uncorrected:
output projections `bg_head[-1]`, `time_head[-1]` (the paper excludes the output
layer) and the AdamW group. `--no-wd-correction` restores constant decay.

**Weight EMA.** `θ_ema ← decay·θ_ema + (1 − decay)·θ` over the float state after
each accepted step; swapped in for validation only. Hypo recall and other
threshold metrics are very sensitive to small parameter shifts, and Muon's
per-batch jitter made consecutive validations disagree while loss fell smoothly;
averaging over about a thousand steps removes that. `EMA_DECAY = 0` disables it.

**Non-finite steps.** A non-finite value must reach the loop's guard around
forward, loss and backward, not abort in a deep assert. `dilate.py` keeps only
shape asserts; `kovatchev_f_inv` scrubs non-finite inputs before its clamp; the
EMA skips non-finite weights. The guard halves the optimizer state or restores
from the EMA and continues.

**Checkpoints.** `polyphemus_best.pt` at each new `val_loss_total` minimum;
independent periodic `polyphemus_step_{N}.pt`. Each holds `training_config`
(architecture), normalization stats, EMA shadow, weighting module, and the
`arch_version` (`risk-v7`) / `loss_schema` tags. Resume and the exporter's
`load_model` refuse another `arch_version`. No clinically-selected checkpoint:
risk-space geometry and band-edge detectors already carry the clinical bias.


## Validation

Every `VALIDATION_INTERVAL` steps, on a fixed held-out pool of
`VALIDATION_N_PATIENTS` patients, under EMA weights.

- **Sample sizes.** The batched loop scores the whole pool. The counterfactual
  probe runs one window at a time (eight arms over one fixed context), so it reads
  only the leading `VALIDATION_PROBE_N_PATIENTS` windows. Windows end at their
  row's boundary, so scored horizons are 30 / 60 / 120 min, all from one forward,
  with no roll. Each figure carries its denominator (`cf_n`, `bg_rmse_{h}_n`,
  `night_bg_rmse_{h}_n`); `n = 0` means the probe did not run.
- **Outputs.** `logs/validation_log.csv` is the record and holds every metric.
  Stdout gets a `Metric | Value | Prev` table, coloured against published
  thresholds, with trend arrows, carrying the families worth a glance at a
  1000-step cadence — calibration above all, since `val_loss_total` can improve
  while the band misses its level.
- **Empty values.** An empty section drops its header. In a per-horizon,
  per-region or per-`d` family an empty bin shows `—` in place; a standalone row
  with no value is omitted. A vanished row would read as uncomputed, and `0` as a
  zero rate.
- **One forward per batch.** `val_loss_total`, selection and the horizon-keyed
  clinical suite all read it, on samples as built, dose policy included. Past a
  2 h horizon it is scored twice: first 2 h under plain names, whole horizon with
  a `_<H>h` suffix on pooled figures. Per-minute figures appear once. Selection
  uses the whole-horizon `val_loss_total`. Always conditioned, so no `uncond_*`
  columns.

### The forecast protocol

`metrics/protocols.py` defines the one protocol:

| Protocol | Withheld | Columns | Baseline |
| --- | --- | --- | --- |
| forecast | the trailing `PREDICTION_PATCHES` patches | per horizon | persistence |

Every per-`d` bin holds the same window count, `fc_n`. Every fan metric reports
per `d`; each pooled figure from `metrics/scoring.py` carries a warning that it
mixes horizons, and none is a selection metric. `protocols.RunReport` records
windows scored, `n_ctx`, and kept/dropped segment and window counts per cohort, so
two context widths cannot silently score different window sets.

### Scoring rules

`metrics/scoring.py`, each binned on `d`, mg/dL in and out:

- **CRPS** — strictly proper, whole fan;
- **Winkler** — interval score per nominal central level;
- **coverage with sharpness** — width always beside coverage, since any band
  widens to any coverage;
- **joint coverage** — whole path inside the band, labelled apart from the
  per-step marginal that bounds it;
- **hypo alarm operating curve** — sweeps the band-edge τ; detection rate, false
  alarms per day and **median lead time in minutes** together, since a detection at
  a two-minute lead is not a usable alarm.

No pass/fail thresholds; `metrics.protocols.threshold` raises.

### Table sections

| Section | What it carries |
| --- | --- |
| Training & internal losses | `val_loss_total` and `val_loss_Q`, the selection scalar and its pinball half |
| BG forecast (RMSE / MAE) | Single-pass horizons, 30 / 60 / 120 min, both error measures |
| Quantile calibration | Marginal 90 % band coverage and inner-50 % coverage with their widths, `sign_balance` at the far horizon, and joint coverage of the whole path |
| Relative error & derivative tracking | MARD per horizon, the rate-of-change correlation, and median roughness pooled and at the far patch |
| Amplitude & excursion shape | The mean-collapse detectors: per-patch and per-excursion amplitude ratio, gain, correlation, and the overshoot/undershoot split |
| Conformal probe @ excursion peaks | Raw against region-binned coverage, each with the width that bought it, and both hypo-escape rates |
| Clinical error grid (Clarke) | All five zone shares, A+B, and all five again per horizon |
| Clinical error grid (DTS) | All five pooled zone shares and all five per horizon, uncoloured |
| Clinical accuracy (CG-EGA) | Per-region accurate, benign and erroneous fractions |
| Longitudinal excursions & TIR | Pooled hypo/hyper detection, time-in-range error, and the same detection per 30-minute bucket |
| Nocturnal | Nocturnal hypo AND hyper recall/precision |
| Counterfactual dose-response | The two dose directions and insulin monotonicity (skipped under the events layout and under the blind policy) |
| Time-of-day probe | The whole probe: MAE pooled and at high confidence, the three accuracies, bias / std / p90 / gross-error rate, confidence, and the within- and cross-window jump witnesses |

CSV only: proper scoring rules per `d`, the hypo alarm curve, nocturnal duplicates
of Clarke, MARD and CG-EGA, and the DILATE shape/TDI split. The two log-σ go to
the per-step training log.

- **Pooled vs `@{h}`.** A pooled grid share covers every horizon step and moves
  with the horizon mix; `@{h}` is the single step, comparable to published grid
  figures. Both grids report both.
- **Colour vs trend.** Set separately. Marginal coverage improves toward its band
  midpoint. Joint coverage rises toward the smallest marginal in scope, so it
  trends higher-is-better but is coloured against its own acceptable band.
- **Clarke vs DTS.** Not interchangeable. Clarke zones describe the treatment error
  a wrong reading causes; DTS zones are contours of a risk function elicited from
  206 clinicians, asymmetric in over/under-estimation. DTS is uncoloured (no
  published threshold) and has no A+B (its source calls A+B inappropriate; zone A
  alone is the measure).
- Level metrics read `pred_bg = f_inv(median)`, range-asserted on entry. Excursion
  detection is the exception.

### Band-edge detection

Detection reads **band edges**, not the median (the conservative choice). Hypo
fires when the `HYPO_ALARM_QUANTILE_TAU` lower edge is below `BG_HYPO_THRESHOLD`;
hyper when the `HYPER_ALARM_QUANTILE_TAU` upper edge is above
`BG_HYPER_THRESHOLD`. Taus are picked from `QUANTILE_LEVELS` by value, never index.

Recall is strict. Precision forgives a false alarm whose edge is within
`EXCURSION_PRECISION_TOLERANCE_MGDL` of truth (sensor noise near a threshold);
those rows carry `±k`. Tolerance zero gives the plain confusion matrix.

Per-horizon targets decline with horizon: near-term detection is set by insulin on
board; two-hour detection is information-limited. They are display-only constants
in `train.py` and never touch loss, CSV or selection.

### Rate-of-change rows

- `roc_corr`, `roc_rmse`, `trend_gain_beta`: per-patch 30-minute ΔBG, since the
  5-minute CGM difference is mostly sensor noise.
- `trend_amp_ratio`: predicted / true ΔBG std. Isolates amplitude from direction;
  falls toward 0 when the forecast goes flat.
- `bg_curve_corr`: correlates `pred − anchor` with `true − anchor`, scoring shape,
  not level.
- Excursion amplitude: forecast vs true amplitude at each window's true peak, where
  damping shows most, plus over/undershoot fractions.

### Probes

**Counterfactual.** Perturbs the horizon's announced doses against a baseline
forecast: carbohydrate must raise glucose, insulin lower it, a dose sweep move it
monotonically. Validates the what-if path. Diagnostic only.

Each row prints the simulator's answer beside the model's, from
`sim_dose_reference.py`. It injects the same two doses into a deep copy of the
simulator at 240 cache-row boundaries, behaviour off, against an undosed twin with
identical noise; divides the 120-minute difference by the dose's logged curve mass
in the horizon (mg/dL per gram; insulin per unit times ICR); and writes median,
10th and 90th percentiles to `sim_dose_reference.json`, stamped with the
polyphemus-sim commit. It also measures noise-free tail roughness (four arms, a
generator whose normal draws are their mean), the target for `median_roughness` and
its far-patch companion. Without the file the table prints `ref unknown`.
Regenerate after any polyphemus-sim change:

```bash
python sim_dose_reference.py --rows 240 --workers 8
```

No rescue share here: the baseline is the model's own undosed forecast, so the
denominator would be predicted lows, not real ones. *Rescue* below is the only
rescue metric.

**Conformal coverage.** Fits on a deterministic 60 % of validation windows, tests
excursion-peak coverage on the disjoint 40 %, raw vs region-binned, each with mean
band width, in the same call. The sample is small, so figures are directional; the
deployable correction comes from `calibrate_conformal.py` after training.

### Tail-arm breakdown

The same forward, split by tail arm. `data.py` carries the arm index and its two
boundary doses (intended bolus U, logged carbohydrate g, zero if absent) through
`_build_sample` and `collate_fn`. A window with no cache row has arm `-1`, no
group.

Eighteen groups: the four arms; the two bolus arms by intended bolus
`0.5–2 / 2–6 / 6–12 / 12–20 U`; the two carb arms by grams `5–15 / 15–40 / 40–120 g`.
Per group: window count; RMSE at 30 / 60 / 120 min; `median_roughness` and
`median_roughness_far`; the same two for the true target in risk space, raw and
3-point moving average (the noisy truth's roughness is the model's floor); 90 %
coverage and width at 120 min; share of true tails below 40 mg/dL; mean true BG
at 120 min. Columns `arm_<group>_<metric>` in the CSV and `val_history`; one table
row per populated group, after the other sections.

**Rescue.** Over up to `VALIDATION_PROBE_N_PATIENTS` rows, a row's `none` sample is
paired with its dosed twin (`carbs` for low, `bolus` for high) sharing context and
width. Of rows whose `none` tail crosses the threshold after the 30-minute rescue
lag, each side reports the share whose dosed tail does not: low `< BG_HYPO_THRESHOLD`
by carbohydrate, high `> BG_HYPER_THRESHOLD` by bolus. Measured off truth (the
simulator reference) and off the model's two medians, on the same rows; each share
carries its own conditioning count.


## Conformal calibration

The bands are over-confident at excursions, more at the lower edge. Split-conformal
recalibration fixes coverage without moving the median: pure numpy, mg/dL, outside
loss and model. `SPEC/inference.md` §8.4 specifies apply and fit (side-aware order
statistic, exchangeability); `conformal.py` implements them.

- `conformal.py`: one marginal correction, valid on average.
- `mondrian.py`: one per **region bin**, valid per regime. The region is the
  median's mean over the final patch. `REGION_EDGES` puts its single edge inside
  the euglycaemic band, not at a clinical threshold, which would split the
  alarm-deciding windows across two fits and starve the low bin. The median is
  fixed, so bins don't change after correction.
- Bins under `MIN_N_OWN_FIT` take the marginal delta, recorded in the fit: below
  that count the extreme level's offset **is** its most extreme residual. Each bin
  reports `n`, distinct patients and mean width beside coverage.

`calibrate_conformal.py` fits on the disjoint reserved partition and stores
`ckpt['conformal_delta']`, valid for the simulator path only. The real-data
harness re-fits **per cohort** on each cohort's calibration split. Export ships
none.


## Report metric basis

Every record names its basis:

- **Median line**, `f_inv(median)`: what published forecasters report; the basis
  for peer comparison and selection scalars.
- **Band-scored**, `clip(true, q[METRIC_BAND_TAU_LO], q[METRIC_BAND_TAU_HI])`:
  distance to the nearer inner-band edge, zero inside. Describes band geometry;
  bounded above by median-line error and → 0 as the band widens, so it neither
  orders checkpoints nor compares with point forecasts.

A degenerate band reproduces median-line numbers exactly. Persistence has no band,
so the skill baseline is a point forecast under both. Per horizon, realized band
coverage and mean width (mg/dL) sit beside the headline.


## Normalization statistics

`normalization_stats.json`: `{mean, std}` for `bg_absolute` (risk space),
`carb_intake` and `insulin_combined` (log1p space). Consumers apply the forward
transform before normalizing and the inverse after. `bg_masked` has no entry.

Sources, same output: `python normalization.py` (simulated independent patients,
Welford) or `polyphemus-sim/cache_simulator.py` (beside `meta.json`).

The pool must match training's skill mix and post-warmup window, or every input is
silently mis-scaled. `normalization.py` seeds `master_seed + 1_000_000 + i`;
training hashes seeds over the full 63-bit space. The ranges overlap, but a
collision is astronomically unlikely.

The pairs depend on the Kovatchev constants, `RISK_SPACE_CHANNELS` and
`SPARSE_LOG1P_CHANNELS`; changing any invalidates the file.


## Simulator cache

The Python simulator dominates per-batch cost and starves a fast GPU.
`polyphemus-sim/cache_simulator.py` pre-generates post-warmup trajectories;
`T1DMAIDataset(cache_path=...)` reads them. No pool ships here. Each build writes a
`DATASET.md` (geometry, glycemic mix, per-channel storage). Pools without
counterfactual tails are rejected.

**Row geometry (`SPEC/cache.md`).** `context_steps` of behaviour-on context ending
at a boundary, then four behaviour-off `tail_steps` continuations, arms `none`,
`bolus`, `carbs`, `bolus_carbs` in frozen order. A sample draws one arm, appends
its tail, crops context from the right, so doses and target share an arm. The
on-the-fly path uses the same builder (`data.simulate_row`).

**Layout** (`<out_dir>/`): one file per context channel;
`tail_<channel>.b2nd` `(pool_size, 4, tail_steps)`; raw `icr.npy`, `skills.npy`;
`normalization_stats.json` over context and tails; `meta.json` last, as the
completion sentinel, with `cache_format` `'blosc2-ndarray-v5'` (the only one read).

**Build.** Workers stage rows into per-channel `.npy` memmaps in
`<out_dir>.partial/` (parent RAM near zero). A single-threaded pass transcodes each
to compressed `.b2nd` and deletes the staging file; separate because out-of-order
writes into a compressed array cost a decompress–modify–recompress per row. The
directory is renamed into place after every flush, so a crashed build never loads.

**Validation on load.** `T1DMAIDataset.__init__` checks format, channel list, tail
geometry and arm order, warmup hours, `dt_minutes` and uniform-sample probability
against the runtime config, raising on mismatch. Geometry comes from the cache's
own keys. The `pool_size × n_timesteps` shape check runs in `_load_cache` on the
first row read in a DataLoader worker; the open is lazy so handles are not pickled
across the fork. `params` (hypoglycemia oversampling, seed salt) is **not**
checked, so different glycemic mixes are both accepted.

**Compression.** `.b2nd` chunks `(rows_per_chunk, T)`, byte-shuffle + zstd;
shuffle separates high-entropy mantissa bytes from low-entropy exponent bytes. On a
million-row pool: ~1.3–1.7× on dense physiologic channels, 27–539× on
near-constant ones, ~2.4× overall (`DATASET.md` has each pool's ratios). Smaller
chunks waste less per single-row read but shrink zstd's window. Default 32 rows:
`32 × n_timesteps × 4 B`, ~258 KB per channel at 2016 steps.

**Resident memory.** Nothing is mapped. Reads use ordinary file I/O and decompress
one chunk per channel into a fresh array. Compressed bytes stay in the page cache,
shared by workers and reclaimable. Mapping would pin each touched chunk in every
worker that read it (blosc2 exposes no mapping to `madvise`), growing toward the
whole compressed pool under random access.

**Bolus-only cap (experimental, off by default).** `MAX_BOLUS_ONLY_U` /
`--max-bolus-only-u U`: a training sample drawing `bolus` from a row whose intended
boundary bolus exceeds `U` redraws uniformly among the other three arms;
`bolus_carbs` is uncapped. The redraw has its own RNG substream and runs only when
it fires, so unset is bit-identical. Validation and calibration slabs refuse it, so
capped and uncapped runs score the same windows. Recorded in `training_config` and
`logs/resolved_config.json`.

**Reuse.** Index → row by `patient_seed % slab_size` in the partition's disjoint
slab. The origin is pinned to the boundary, so a reused row varies only in arm and
context width — 4 × 169 = 676 windows — and its target is one of four tails.
Stored float32, below the simulator's noise floor. If the pool is smaller than the
run's sample count, the dataset prints a one-line reuse factor.


## Inference and export

`inference.py` holds three modes; `SPEC/inference.md` §9 specifies them.

- **Standard.** `predict`: one forward over the trailing `PREDICTION_PATCHES`, with
  zeroed glucose, the `bg_masked` bit, and the announced plan or zero-dose
  baseline. Flagged context patches pass as gaps; `_assert_mask_announced` runs
  before every forward. Optional conformal correction, bands only. The zero-dose
  baseline is `normalize(0)` per channel, **not** `z = 0`, which decodes through the
  log1p inverse to a phantom dose.
- **What-if.** Same forward, other plan values. A baseline is another call.
- **Rolling.** Glucose-only re-feed: median → mg/dL → normalization → the new
  context patches' glucose slot, `bg_masked` cleared. Plan slots from the caller's
  callback or the zero-dose baseline. The context drops its oldest patches at
  `MAX_CONTEXT_PATCHES`. Band offsets carry in quadrature (`carry_spread`, above).
  Requires `normalization_stats`.

**Export.** `exporters/modified_forward.py` takes `patches` and an external
additive float mask at fixed `T`, `NEG_FILL = -30000.0`, built by the training rule
with horizon and flagged gaps masked. `NEG_FILL`, not `-inf`, keeps an fp16 NPU
softmax finite and underflows to the same zero in fp32. The graph is cut at
`head_raw` `(B, P, S, 1 + 2·N_SPREADS)`; anchor, assembly and decode belong to the
consumer. It also emits the time-probe logits and `hidden`, every patch's
final-normed state. `bg_head`'s weights, `step_weight` and `spread_growth` are
written alongside, so a consumer can take the last `P + 1` rows of `hidden` as
nodes, apply `step_weight`, run the head outside the graph, and adapt it without
re-exporting.

The descriptor is `schema_version` 2 and names `SPLINE_NODES = P + 1` and the
spread growth. `load_model` refuses an `arch_version` other than
`config.ARCH_VERSION`. Each engine module checks on host that the modified forward
matches the stock `head_raw` for a plain forecast and for a context gap.


## Parameter count

Computed, never targeted. Per block: FFN `3 · D_MODEL · FFN_DIM` and attention
`4 · D_MODEL²` dominate; norms are negligible. Times `N_LAYERS`, plus patch
embedding and both heads. The glucose head shares weights across steps, so horizon
length enters only via `step_weight`, `P · PATCH_SIZE · (P + 1)`, and
`spread_growth`, `(P + 1) · 2 · N_SPREADS`.

`resize_model.py` with no flags builds the model on the `meta` device and prints
the architecture and its exact count.

# T1DMAI architecture

> [!CAUTION]
> **Research and educational use only — not a medical device.** T1DMAI is a
> research artifact with no clinical validation and no regulatory clearance. It
> must not be used for medical, diagnostic, dosing, or treatment decisions. See
> the [README](README.md) for the full disclaimer.

This document specifies the model and how it is trained: the tensors, the blocks,
the heads, the loss, the optimiser, and what validation measures.

It is **not** the inference contract. How a consumer loads a checkpoint and turns
the head's raw output back into mg/dL — the three spaces, the exact Kovatchev
constants, the quantile-assembly algebra, the decode recipe — is specified once
for the whole suite in
[`T1DMCOMMON/SPEC/inference.md`](https://github.com/0xdeadf1sh/T1DMCOMMON), and
[`docs/INFERENCE.md`](docs/INFERENCE.md) maps it onto this repository. Where the
two touch, that specification is authoritative and this document defers to it.

Every numeric dimension lives in `config.py`, which holds the current values.
Formulas here stay correct across a `resize_model.py` resize; literal values do
not.


## Contents

- [Overview](#overview)
- [Dimensions](#dimensions)
- [The forecast objective](#the-forecast-objective)
- [Inputs](#inputs)
- [Encoder](#encoder)
- [Heads](#heads)
- [Loss](#loss)
- [Optimisation](#optimisation)
- [Validation](#validation)
- [Conformal calibration](#conformal-calibration)
- [Report metric basis](#report-metric-basis)
- [Normalization statistics](#normalization-statistics)
- [Simulator cache](#simulator-cache)
- [Inference and export](#inference-and-export)
- [Parameter count](#parameter-count)


## Overview

An encoder-only transformer over patches of CGM glucose, carbohydrate
appearance and insulin action. A window is a **context** of observed patches
followed by a **horizon** of `PREDICTION_HORIZON_HOURS`, whose glucose is
withheld while the other two channels keep their true or announced values. The
model emits a fan of `N_QUANTILES` blood-glucose quantiles per 5-minute step of
every horizon patch.

The model forecasts and does nothing else: the withheld patches are always the
window's last `PREDICTION_PATCHES`, in training, in validation and at inference.

One model covers every hour of the day; there is no day/night split and no
per-patient parameter.

The forecast is produced and optimised in **Kovatchev risk space**, not mg/dL.
The transform warps the glucose axis so that a fixed *mg/dL* error costs more
loss at low glucose than at high — a 20 mg/dL miss costs about four times the
risk-space error at 60 mg/dL that it does at 300.
That is the whole mechanism behind the model's hypoglycemia bias: no term in the
loss mentions hypoglycemia, and nothing is focally reweighted. Glucose enters
through the same transform, so input, output, target and loss share one space,
and only the reporting layer converts back to mg/dL.

The constants are re-anchored so that `f(40) = −√10` and `f(400) = +√10`. Those
anchors are not the clamp. `SPEC/invariants.md` §4 governs both, and distinguishes
this *model* risk space from the *clinical* LBGI/HBGI space the simulator uses.


## Dimensions

`resize_model.py` rewrites the settable constants in place and recomputes the
parameter count. It refuses to write unless `HEAD_DIM = D_MODEL // N_HEADS` lands
in `{16, 32, 64, 128}` — outside that set `scaled_dot_product_attention` falls
back to the math kernel and materialises the full `T × T` matrix — and unless
`PATCH_SIZE` divides 12, so a whole number of patches tiles the hour.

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

Derived, not settable:

| Constant | Definition |
| --- | --- |
| `N_INPUT_FEATURES` | 4 — `[bg_absolute, carb_intake, insulin_combined, bg_masked]`, of which the leading three are normalized signal channels |
| `PATCH_DIM` | `PATCH_SIZE × N_INPUT_FEATURES` |
| `PREDICTION_PATCHES` | `PREDICTION_HORIZON_HOURS × 60 / (PATCH_SIZE × 5)` |
| `MAX_SEQ_LEN` | `MAX_CONTEXT_PATCHES + PREDICTION_PATCHES` |
| `N_QUANTILES` | `len(QUANTILE_LEVELS)` — `SPEC/invariants.md` §6 fixes the levels and their ascending order for the whole suite |
| `N_SPREADS` | 3 — spreads per side; the head emits `1 + 2·N_SPREADS` values per step |

At the released defaults a patch is 30 minutes, the context runs 48–336 patches
(24–168 h), and the horizon is 4 patches (2 h). The floor sits
far above every autocorrelation length `T1DMSIM/diff/README.md` §0.5 measures,
covers one full basal cycle, and leaves ample context for the 8-hour
nocturnal roll.


## The forecast objective

A sample's window is `T = n_ctx + PREDICTION_PATCHES` patches, `T ≤ MAX_SEQ_LEN`:
`n_ctx` context patches followed by the horizon. Training draws `n_ctx` uniformly
in `[MIN_CONTEXT_PATCHES, MAX_CONTEXT_PATCHES]` per sample.

`data.mask_horizon` writes the horizon: on the window's last
`PREDICTION_PATCHES` patches the glucose feature is zeroed and the `bg_masked`
bit is set, and under the blind policy the two dose features take the zero-dose
fill there as well. The collate left-pads, so the horizon is the trailing slice
of every batch row whatever its `n_ctx`, and the head reads it by slice. There is
no span sampler, no padded head slot and no validity flag.

`d` — the horizon patch number, `1..PREDICTION_PATCHES` — is the axis every fan
metric bins on. Each window supplies exactly one patch at each `d`, and the
30 / 60 / 90 / 120-minute columns are `d = 1..4`.

### CGM gaps in the context

The `bg_masked` bit also marks a context patch whose glucose was not measured —
a sensor gap in a real-data window. A gap patch withholds its glucose, keeps its
logged doses under either dose policy, is blocked from visible rows by the
attention mask, and has no head row. The attention mask is built from the bit,
never from position, so a gap and the horizon are withheld by one rule. The last
context patch is never a gap: the anchor is read off it, and
`inference._assert_mask_announced` refuses a window that flags it. Simulator
windows carry no gaps.


## Inputs

Four features per 5-minute step: three signal channels and one bit. There are no
time-of-day features — day and night are inferred from the trajectory alone.

| Feature | Units | Transform before the model |
| --- | --- | --- |
| `bg_absolute` | mg/dL | Clamp to `[BG_CLAMP_MIN, BG_CLAMP_MAX]`, Kovatchev `f`, z-score |
| `carb_intake` | g / step | Floor at 0, `log1p`, z-score |
| `insulin_combined` | U / step | Floor at 0, `log1p`, z-score |
| `bg_masked` | bit, one value per patch | None — it is never normalized |

`log1p` is near-linear near zero, so the dense basal baseline passes through
almost unchanged while rare meal and bolus spikes are compressed out of
the channel's standard deviation. `normalization.py` holds the membership sets —
`RISK_SPACE_CHANNELS` for glucose, `SPARSE_LOG1P_CHANNELS` for the other two —
and every forward and inverse transform consults them, so the pipeline stays
invertible. `bg_masked` is in neither set: it carries no mean, no std and no
`log1p`, which is why `CHANNEL_NAMES` has three entries where
`N_INPUT_FEATURES` is four.

The carbohydrate is the patient's guessed grams at their guessed glycaemic index,
and the insulin is the dose they injected, before the site-quality factor. What
drives the simulated glucose is held back (`SPEC/cache.md` §4).

All three signal channels are the **raw post-noise** simulator signals. There is
no smoother anywhere, on the inputs or the target. The same raw glucose is the
model input, the forecast target and the anchor, so there is no input/target
asymmetry, and a live CGM stream needs no on-device filter to reproduce.

Insulin sensitivity and hepatic glucose output stay in the cache but never reach
the model. They are internal states a real CGM cannot observe, so withholding
them forces the model to forecast from signals deployment can supply.

`carb_intake` and `insulin_combined` are **rates**, not ingestion and injection
instants: grams entering the blood and units acting in each 5-minute step.
Pretraining takes them from the simulator directly. A record that logs bare amounts
instead is converted by `metrics/core/features.py`, which convolves them with
population-mean kernels. A record whose events already carry their resolved series
supplies them on `Segment.carb_curve` / `Segment.insulin_curve`, which bypass the
kernels; the transforms in the table above are unchanged either way.

### The index map

Every patch carries all four features, step-major, so feature `f` is the stride
slice `[:, f::N_INPUT_FEATURES]`. On a **masked** patch:

- `bg_absolute` is **zeroed** — it is what the model predicts;
- `bg_masked` is 1.0 in all `PATCH_SIZE` step-major columns of feat 3;
- `carb_intake` and `insulin_combined` **still carry the carbohydrate-appearance
  and insulin-action curves, per 5-minute step** — not the moment of eating, not
  the injection instant, and not a delivery schedule (`SPEC/invariants.md` §5): the
  simulator's exported values during training, the caller's announcement at
  inference.

The masked set is **announced, not inferred**. A context gap is not positional,
and `z = 0` in a withheld glucose slot decodes to an ordinary reading rather than
a sentinel, so feat 3 is the only thing that tells the model which patches carry
no glucose. `data._pad_and_mask` and `inference._assert_mask_announced` each
assert that the bit is constant across a patch's columns and that every horizon
patch carries it, and both build the attention mask from it.

The model is therefore always conditioned on a declared plan. There is no
conditioned/unconditioned split, which is why what-if forecasting is a property
of the forward pass rather than a separate mode — announcing a different plan
just writes different values into the two dose slots.

`config.CHANNEL_TO_FEAT` is the single mapping from an announceable output
channel to its input feature slot. Both the data pipeline and the inference
override path read it, so no second offset literal exists.

### The anchor

One anchor per window, in mg/dL, reaching the model as `(B,)`: the last step of
the last context patch (`data.anchor_step`), the last glucose observed before the
forecast. `assemble_quantiles` anchors every horizon step's median at
`f(anchor_bg)`.

Training and inference reach the value by two paths that agree in value but not
in mechanism: `data._build_sample` reads the raw mg/dL trajectory at the anchor
step, while inference and export reconstruct the same physical value from the
context cell via `utils.last_bg_mgdl_from_context` — un-z-score, then the inverse
risk transform — matching to a sub-ulp round-trip difference. Only a visible cell
may be indexed: feat 0 of a masked patch is a legal-looking `z` that decodes to a
plausible glucose, so a wrong index yields a wrong anchor rather than an error.


## Encoder

### Patch embedding

`PATCH_SIZE` consecutive timesteps become one token: `PATCH_DIM` raw values
through a single `Linear(PATCH_DIM, D_MODEL)` with bias. The bias matters because
a masked patch's glucose slots are a hard zero — a legal reading rather than a
sentinel — and a learned offset lets the projection use the `bg_masked` bit to
tell the two apart.

There is no patient embedding. `forward` takes no patient argument; identity is
whatever the context window implies.

### Position

One signal, relative: **RoPE** on Q and K, at base frequency `ROPE_BASE`. The
cosine and sine tables depend only on sequence length and head dimension, so they
are built once per forward pass and shared across every block. Nothing else
biases a logit by the distance between its two positions, and every head carries
the same positional signal.

### Block

Pre-norm, two residual writes per block, so output projections initialise at
`base_std / sqrt(2 · N_LAYERS)`.

```
x = x + TemporalSelfAttention(RMSNorm(x))
x = x + SwiGLU(RMSNorm(x))
```

Attention is standard multi-head with per-head RMSNorm applied to Q and K before
RoPE, which bounds the logits and stops gradient spikes through a deep stack.
SwiGLU is `(SiLU(x W1) ⊙ x W3) W2`, no biases. RMSNorm is
`x / sqrt(mean(x²) + 1e-6) · gamma`, no bias and no mean subtraction. Everything
runs natively in fp32.

A final RMSNorm follows the last block.

### Attention mask

The mask follows the visible/masked/padding labelling, not a position rule:

| | to visible | to masked |
| --- | --- | --- |
| **from visible** | attend | **blocked** |
| **from masked** | attend | attend |

A masked patch is a horizon patch or a context gap. Horizon patches are decoded
jointly, so they attend to each other in both directions. The one blocked region
is what prevents a future leak: nothing the model must predict can influence the
evidence's representation.

Shorter contexts are left-padded to the batch maximum, never to `MAX_SEQ_LEN`.
Padding rows and columns are blocked outright; the diagonal is then forced True
at every position, padding included, so a padding row attends only to itself and
its softmax is never fully masked. Padding outputs are never read — the heads
take the trailing rows, and padding sits on the left.

`utils.create_attention_mask_from_visible` builds it in four lines, all four
load-bearing, and memoizes nothing: the context length and any gaps vary per
sample, and no cheap key identifies the masked set, so a memo would hand one
sample's mask to another with no shape error. The mask reaches `scaled_dot_product_attention` as a **bool**
(True = attend); a per-sample `(B, T, T)` mask gains the head axis in
`T1DMAI.forward` before it gets there, since broadcasting aligns from the right
and would otherwise put the batch axis onto the head axis. Nothing additive is
materialised per layer.

The fused kernel returns no weights, so `TemporalSelfAttention` carries a
diagnostic tap: `attn_sink`, `None` everywhere but on the attribution path.
Armed, it collects `model.attention_weights(q, k, attn_mask)` — the same softmax
the kernel forms internally, computed from the same post-QK-norm, post-RoPE `q`
and `k` — as one `(B, H, T, T)` tensor per layer per forward. The branch is
static and the forward value is unchanged, so the training step and the exported
graph see nothing of it.


## Heads

The glucose head and the time probe read the final-normed hidden states of the
trailing `PREDICTION_PATCHES` rows by slice; row `p` is horizon patch `p` for
every batch row because the collate left-pads. The time probe takes the `P`
horizon states as they are, one `D_MODEL` vector per patch; the glucose head
takes a per-step state interpolated from them and the last context patch.

### Blood-glucose quantile head

A 3-layer SiLU MLP, `Linear(D_MODEL, BG_HEAD_HIDDEN) → SiLU → Linear → SiLU →
Linear(BG_HEAD_HIDDEN, 1 + 2·N_SPREADS)`, run once per 5-minute step on a state
interpolated from the trunk's patch states. A channel is the median offset or one
of the `2 · N_SPREADS` spreads, in a frozen column layout that is also the export's
graph cut:

```
H        = step_states(x)                          # (B, P, S, D_MODEL)
head_raw = bg_head(H)                              # (B, P, S, C)
```

**The step state is a learned linear map over node tokens.** The nodes are the
last context patch and the `P` horizon patches, `x[:, T-P-1:]`, and
`utils.step_states` gives every horizon step a weighted sum of those `P + 1`
node states. The weights are `model.step_weight`, a free
`(P·PATCH_SIZE) × (P + 1)` parameter with no row-sum or sign constraint. It is
initialised at `utils.forecast_step_weights()`, the uniform cubic B-spline with a
left neighbour and no right one (`bspline_step_weights(P, True, False)`), and
that construction draws nothing from the RNG.

At initialisation a patch seam is interior to the same spline as the steps
around it, so the input path carries no jump in value or slope there. Training
moves the map freely; `training_log.csv` records its Frobenius distance from the
spline (`step_w_drift`) and its largest row-sum departure from 1
(`step_w_rowsum_dev`). The head sees no position input.

The final layer initialises at `std = BG_HEAD_INIT_SCALE`, so at step 0 the head
output is near zero, the median offset is near zero, and the forecast is a flat
persistence line at the anchor.

### Quantile assembly

`utils.assemble_quantiles` turns `head_raw` into the ascending fan. It is the
single chokepoint — training, `predict` and `predict_rolling` all pass through
it, so a config change propagates identically everywhere. The exact algebra is in
`SPEC/inference.md` §8.1; what matters here is why it has the shape it does.

**The median is pointwise; the spreads are tied to the horizon.** Every step's
median comes from its own delta and the window's anchor. Each spread level is its
mean over the horizon, scaled per step by `1 + β·|Δm|`, `Δm` detached. The band's
time profile is therefore the median's: when a bolus drives the median down, the
edges follow it, and pinball, which blurs shape under timing uncertainty, sets
only the width.

**The band grows away from the origin.** A horizon mean alone is one width for
every step, so the band would be too wide at the forecast's first step and too
narrow at its last. A growth table `g` (`utils.spread_growth_table`) restores that
growth: one positive factor per step and per level, each level averaging 1 over
the horizon, shared by every window.

The table is learned. `model.spread_growth` holds `(P + 1) × 6` raw knots, one
per patch boundary from the origin to the horizon's end, and
`g = √d · lerp(softplus(knots))`, `d` the steps from the forecast origin, then
normalised per level. The knots start where the multiplier is 1, so training
begins at the random-walk profile `√d / mean √d` and pinball moves it from there.
Glucose error does not grow like a random walk over a long horizon: it rises
faster than `√d` in the first hour and saturates later, and a fixed `√d` over 8 h
leaves the band too narrow in the middle and too wide at the end. A window still
sets one width per level, so pinball cannot shape one window's band.

**The median is anchored, not integrated.** A step's median is `f(anchor_bg)`
plus the head's offset for that step, so it cannot accumulate across patches and
it starts at persistence. Continuity along the horizon comes from the spline the
head reads, not from this assembly.

**The spreads are monotone by construction.** Each passes through a softplus and
a floor of `BG_QUANTILE_SPREAD_MIN`, then accumulates outward from the median, so
the fan is strictly ordered with a guaranteed minimum gap and `q_tau[..., i]`
matches `QUANTILE_LEVELS[i]` index for index.

`carry_spread` seeds the accumulation on both sides, per level — six risk-space
offsets in the spread columns' own layout, `[.75 .9 .95 | .25 .1 .05]` — but no
runtime caller passes it, and it defaults to zero everywhere. Because the assembly
sits inside `model.forward`, `predict_rolling` accumulates its own per-level
spread and applies the identical shift post-forward on the returned fan. The
carry composes with the roll's own offset in quadrature — `hypot(carry, native)`,
independent increments adding variances — so each level resumes across a roll
boundary at the width it reached and the envelope grows like `√n` over `n` rolls
rather than resetting at each seam or growing like `n`. A single carry
shared by the levels would instead re-seed each of them from the outermost one's
accumulation, which flattens the fan into one wide band after the first seam.

### Time-of-day probe

A 2-layer SiLU MLP that classifies each horizon patch's absolute hour into
`TIME_PROBE_N_BINS = 12` circular two-hour bins, whatever the forecast horizon:
the clock's twelve bins are fixed by `T1DMCOMMON/SPEC/invariants.md` §6. It runs
on every horizon patch, with no pooling. There is no clock input, so the hour has
to be inferred from the trajectory.

The target is a wrapped-Gaussian soft label over neighbouring bins, of width
`TIME_PROBE_LABEL_SMOOTH_BINS`, and the loss is cross-entropy against it. Row
`p`'s target is `slot_hour[:, p]`, the true hour of horizon patch `p`. A second
term couples
consecutive windows: `data.py` ships window `k + 1` — the same trajectory shifted
forward one horizon, teacher-forced, at the same context length — and a penalty
ties the two origin-phase estimates to exactly one horizon apart, measured in the
`(cos, sin)` plane so the gradient is stable across the midnight wrap. On a cache
row nothing exists past the tail, so the pair shifts one horizon BACKWARD instead;
the advance is signed, and the coupling is the same. Within a single window the
horizon patches share one forward pass and are already consistent, so no
within-window term is needed.

With `TIME_PROBE_DETACH = False`, the released setting, the probe's gradient
reaches the shared trunk. That is the point of it: the per-patch representations
the glucose head reads are pushed to encode circadian phase, which makes the
forecast time-aware. The forward *value* of `q_tau` and `median` is unaffected
either way — the probe never feeds them — and `L_tod` never enters the validation
loss or checkpoint selection.

Decoding softmaxes the bins, forms the resultant vector, and reads the hour from
its angle and a confidence `R ∈ [0, 1]` from its length. `R` near 1 is a sharp
belief, near 0 an ambiguous one. All of the circular geometry lives in `utils` —
the decode helpers in torch, the clock-face wedge geometry in pure numpy — so the
pygame and matplotlib renderers share one implementation.

`TIME_PROBE_ENABLED = False` leaves the head unbuilt and the forward
bit-identical to a model without it.


## Loss

`risk_loss.risk_total_loss(q_tau, median, true_bg_mgdl, weighting)`, with
`q_tau` `(B, P, S, Q)` and `median` and the target `(B, P, S)`. The mg/dL target
crosses into risk space exactly once, at the top, and every term shares the
result. Every horizon step of every window is supervised.

### Pinball

The check loss over every horizon step and every quantile level:

```
rho_τ(a, b) = (a − b) · (τ − 1[a < b])
L_Q         = mean over (patch, step, τ) of rho_τ(y_risk, q_tau)
```

It calibrates each level to its coverage. τ = 0.5 is retained deliberately as the
pointwise level anchor, dividing labour with the term below: pinball pins the
level, DILATE shapes the trajectory.

### DILATE

Shape and time distortion on the median only, in **one call per batch**. The
horizon is flattened to `(B, P·PATCH_SIZE)` in patch-major order so the time axis
stays monotone. Both sequences go in uncentred, so the gradient carries a level
component alongside the shape. Shape and TDI are each divided by
`H = P·PATCH_SIZE`, so `L_D` is a per-step loss like MSE, its scale does not grow
with the horizon, and `DILATE_ALPHA` weights one mixture at any horizon.

```
L_D = DILATE_ALPHA · shape / H + (1 − DILATE_ALPHA) · TDI / H
```

**Shape** is a soft-DTW *divergence*, `sDTW(m, y) − ½ sDTW(m, m) − ½ sDTW(y, y)`.
The self-terms are necessary because soft-DTW of a sequence with itself is not
zero; subtracting them makes the term and its gradient vanish at a perfect match.
The target self-term is a constant and is detached.

**TDI** penalises pulling the alignment off the diagonal. It equals the soft
alignment contracted with the off-diagonal distance `Ω[i,j] = ((i−j)/H)²`, which
is the directional derivative of the soft-DTW value along `Ω`. Evaluating it as a
one-sided finite difference costs one extra soft-DTW forward and rides on the
existing backward, so no alignment matrix is materialised and no second-order
autograd is involved. The median gradient is the exact TDI gradient to
`O(DILATE_TDI_FD_EPS)`.

The shape and TDI halves are logged beside the combined value as `loss_D_shape`
and `loss_D_tdi`.

The dynamic program is a batched anti-diagonal recursion in `dilate.py`, with a
max-subtracted log-sum-exp softmin. `DILATE_GAMMA` is a softness knob, not an
overflow guard: a single cell peaks at
`(f(BG_CLAMP_MAX) − f(BG_CLAMP_MIN))² = 239.25`, the stabilised softmin is
overflow-free in fp32 down to `γ = 1e-3`, and soft-DTW is 1-homogeneous in
`(cost, γ)`. Smaller γ approaches a hard minimum with a peakier gradient.

`dilate_loss` runs the dynamic program in fp64 whatever the caller's dtype, and
returns its scalars in the caller's dtype. The accumulated cost grows with the
horizon and the error, and its fp32 rounding, divided by `γ` in the backward
recursion and by `DILATE_TDI_FD_EPS` in the finite difference, exceeds the TDI
gradient at an 8 h horizon.

### MSE

The median's mean squared error in risk space over every `(patch, step)` in the
batch:

```
L_M = mean over (patch, step) of (median − y_risk)²
```

It shares DILATE's Kendall-Gal slot:

```
L_DR = (1 − MSE_ALPHA) · L_D + MSE_ALPHA · L_M
```

`MSE_ALPHA = 0` skips the MSE. `MSE_ALPHA = 1` skips the soft-DTW, and `loss_D`
logs as zero. The default `MSE_ALPHA = 0.5` holds for the whole run. Soft-DTW is
strongly concave at a flat median, where an untrained model starts: every
alignment path costs the same there, so any wiggle that warps onto the target
lowers the loss. On its own, DILATE also worsens its own validation score once
the median has shape.

### Curvature

The median's mean squared second difference over the patch-major horizon:

```
L_C = mean over (window, t) of (m[t+1] − 2·m[t] + m[t−1])²
```

It is added to the total **outside** the Kendall-Gal fusion:

```
total = fused(L_Q, L_DR) + CURVATURE_LAMBDA · L_C
```

so its trade against `L_D` is `CURVATURE_LAMBDA`, not `log_σ_D`, which moves
during training. The second difference runs within one window's horizon and
crosses its patch seams. `CURVATURE_LAMBDA = 0` leaves the total unchanged and
logs `loss_C` as zero; a positive value applies at any `MSE_ALPHA`.

Soft-DTW is warping-invariant, so per-step placement is nearly free and the shape
term will buy texture the physiology does not have, most cheaply at the horizon's
last steps. `L_C` is what prices that texture. Its scale reference is the simulator's
own noise-free tail — `median_roughness` in `sim_dose_reference.json`, which the
validation table prints as the target beside the model's.

### Kendall-Gal weighting

The two terms are fused by learned homoscedastic-uncertainty weights rather than
a fixed ratio:

```
total = ½·exp(−2·log_σ_Q)·L_Q + log_σ_Q
      + ½·exp(−2·log_σ_D)·L_DR + log_σ_D
```

Each precision-weighted term is paired with its `+ log_σ` regulariser, which is
what stops a weight collapsing to zero. The two scalars init at
`KENDALL_LOGVAR_INIT` and clamp to `[-7, 7]`.

They live on a small `KendallGalWeighting` module, deliberately **not** on the
model, which excludes them from the weight EMA structurally. They join AdamW in
their own group at `weight_decay = 0` — a log-variance must not decay toward
zero — and serialise under `weighting_state_dict`. Gradient clipping covers the
model parameters only. A log-σ gradient is `1 − e^{−2s}·L`; inside the clip, a
large `L` early in training would shrink every model gradient with it.

This is the entire training objective for the forecast. The time-probe loss is
added to the backward separately and never enters it.


## Optimisation

### Parameter split

Muon takes every parameter with `ndim ≥ 2`, the patch-embedding matrix included,
except `step_weight` and `spread_growth`. AdamW takes the 1-D parameters — norm
gains and biases — plus three zero-decay groups: the Kendall-Gal scalars,
`step_weight`, and `spread_growth`. The last two are an interpolation map and a
table of knots rather than weight matrices, so neither orthogonalisation nor
decay toward zero applies to them. Muon orthogonalises the
momentum buffer with a few Newton-Schulz iterations, which equalises an
anisotropic gradient spectrum; the operation is only meaningful for matrices,
which is why the 1-D parameters go elsewhere.

### Schedule-aware weight decay

A matrix feeding a normalization has its gradient orthogonal to its own weights,
so decoupled decay drives it to a steady state that scales as
`sqrt(2·λ / γ_t)`. Under a cosine schedule `γ_t → 0`, so that target diverges and
the gradient norm climbs over the final steps. AdamC (Defazio 2025) scales the
decay coefficient by `γ_t / γ_max`, pinning the steady state at a
schedule-independent value.

Since `γ_max` is the peak learning rate, the correction factor is exactly the
schedule ratio already computed for the LR, so `_update_lr` sets
`weight_decay = base × ratio` on the corrected group each step. At peak LR it is
bit-identical to plain decoupled decay, so the tuned regime is untouched; the
correction only softens decay as the LR decays.

Muon runs as two groups. The corrected one holds the trunk matrices and the head
*hidden* layers. The uncorrected one holds the two output projections
(`bg_head[-1]`, `time_head[-1]`), following the paper's exclusion of the output
layer; the AdamW group is uncorrected for the same reason. `--no-wd-correction`
restores constant decay throughout.

### Weight EMA

A shadow copy of the model's float state, updated after every accepted step as
`θ_ema ← decay·θ_ema + (1 − decay)·θ`, swapped in around validation and swapped
out again before training continues. Training always runs on live weights.

The motivation is narrow: threshold-crossing metrics like hypo recall are very
sensitive to small parameter shifts, and Muon's per-batch jitter was large enough
in that space that consecutive validations disagreed while the loss was falling
smoothly. Averaging over roughly a thousand steps removes that without touching
the training trajectory. `EMA_DECAY = 0` disables it.

### Non-finite steps

A non-finite intermediate must reach the training loop's guard, which wraps
forward, loss and backward together, rather than abort inside a deep assert.
Three sites cooperate: `dilate.py` keeps only shape assertions, so a non-finite
cost flows out; `kovatchev_f_inv` scrubs non-finite risk inputs before its clamp
so it can never emit a non-finite mg/dL; and the EMA skips blending non-finite
weights, so one transient NaN cannot poison the shadow permanently. The guard
then halves the optimizer state or restores from the EMA and continues.

### Checkpoints

`t1dmai_best.pt` is written whenever `val_loss_total` reaches a new minimum.
Periodic `t1dmai_step_{N}.pt` snapshots are independent of it. Each checkpoint
carries its architecture in `training_config`, plus the normalization
statistics, the EMA shadow, the weighting module, and the `arch_version`
(`risk-v7`) / `loss_schema` provenance tags; a resume and the exporter's
`load_model` both refuse a checkpoint stamped with another `arch_version`. Clinical
metrics stay read-only diagnostics; there is no separate clinically-selected
checkpoint, because the risk-space loss geometry and the band-edge detectors
already carry the clinical bias structurally.


## Validation

Runs every `VALIDATION_INTERVAL` steps on a fixed held-out pool of
`VALIDATION_N_PATIENTS` patients, under EMA weights.

Two sample sizes, not one. Everything scored inside the batched window loop reads
the whole pool. The counterfactual dose-response probe reads the leading
`VALIDATION_PROBE_N_PATIENTS` windows instead, because it spends its forwards one
window at a time and so costs per sample where the rest costs per batch; it runs
eight arms over one fixed context. Every window ends at its row's
boundary, so the scored horizons are exactly the ones a single forward reaches —
30 / 60 / 120 min — and no validation metric rolls past them. Every figure
carries its own denominator — `cf_n`, `bg_rmse_{h}_n`, `night_bg_rmse_{h}_n` —
so the narrower sample is read off the row rather than assumed, and a row at
`n = 0` is a probe that did not run.

Two artifacts: a row appended to `logs/validation_log.csv`, and a table printed
to stdout with columns `Metric | Value | Prev`, coloured against published
thresholds with a trend arrow against the previous run. A section that loses
every row loses its header.

A row of a per-horizon, per-region or per-`d` family whose bin came out empty
renders `—` and keeps its place; a standalone row whose value is unavailable is
omitted. An empty bin is a measurement, and neither way of hiding it is honest: a
vanished row reads as a metric nobody computes, and `0` reads as a rate of zero.

The CSV is the record and the table is a reading surface: every metric reaches
the CSV, while the table carries the families worth a glance at a 1000-step
cadence — the calibration section above all, since `val_loss_total` can improve
whether or not the band holds its stated level.

**One forward per batch.** The training objective is the forecast, so
`val_loss_total`, checkpoint selection and the whole horizon-keyed clinical suite
are read off the same forward, on the sample as the dataset built it — the dose
policy included. That forward is scored twice when the horizon passes 2 h: over
its first 2 h, under the plain column names, and over the whole horizon, each
pooled figure again under a `_<H>h` suffix. Per-minute figures appear once.
Checkpoint selection reads the whole-horizon `val_loss_total`. Because the model is always conditioned, there is one value per
metric — no second unconditional pass, and no `uncond_*` columns.

### The forecast protocol

`metrics/protocols.py` defines the one protocol every evaluation scores:

| Protocol | Withheld | Columns | Baseline |
| --- | --- | --- | --- |
| forecast | the trailing `PREDICTION_PATCHES` patches | per horizon | persistence |

It supplies exactly one patch at each of `d = 1..4` per window, so the
30 / 60 / 90 / 120-minute columns are `d = 1..4` and every per-`d` bin holds the
same window count. `fc_n` is the number of windows scored.

Every fan metric reports per `d`. A figure pooled over `d` mixes a
30-minute-ahead error with a 2-hour-ahead one; every pooled figure
`metrics/scoring.py` emits carries that warning with it, and nothing pooled is a
selection metric.

`protocols.RunReport` bundles what every report run states about its own
conditions: the number of forecast windows scored; the `n_ctx` the figures were
measured at; and the kept and dropped segment and window counts per cohort, so
two context widths cannot silently evaluate different window sets.

### Scoring rules

`metrics/scoring.py` holds five rules, each binned on `d`, each taking and
returning mg/dL:

- **CRPS**, a strictly proper score over the whole fan;
- **Winkler**, the interval score per nominal central level;
- **coverage with sharpness** — the width that bought the coverage is reported
  beside it, never apart, since any band widens to any coverage;
- **joint coverage**, every step of the path inside the band at once, labelled
  apart from the per-step marginal it is bounded above by;
- the **hypo alarm operating curve**, sweeping the band-edge τ and reporting
  detection rate, false alarms per day and **median lead time in minutes**
  together — a detection rate bought at a two-minute lead is not a usable alarm,
  and neither rate shows that alone.

The module defines no pass/fail threshold on any of them, and
`metrics.protocols.threshold` raises rather than return a guess.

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

A **pooled** grid share is over every scored step of the horizon, so it
mixes a 5-minute-ahead error with a 2-hour-ahead one and moves when the horizon
mixture moves. A `@{h}` share is the single step at that horizon, which is what a
published grid figure can be read against. Both grids report both.

`validation_log.csv` carries every metric on every row, this table included and
the three families it does not print besides: the proper scoring rules per `d`, the
hypo alarm operating curve, and the nocturnal
duplicates of Clarke, MARD and CG-EGA (which repeat their all-sample counterparts
on a subset).

A row's colour band and its trend arrow are set separately, because on one row
they disagree. A marginal coverage has its nominal inside its band, so movement
toward the band's midpoint is improvement. Joint coverage does not: it is bounded
above by the smallest marginal in scope and rises toward that bound, so it is
trended as higher-is-better while still being coloured against the band where a
joint figure is acceptable.

The two point error grids are reported side by side and are not
interchangeable. Clarke's zones describe the treatment error a wrong reading
would cause; the DTS grid's are contours of a risk function elicited from 206
clinicians, asymmetric between over- and under-estimation, so the two disagree by
construction on the same pair. The DTS rows are uncoloured because no acceptance
threshold is published for that grid, and no zone A+B figure is derived: its
source states that presenting one is inappropriate and that zone A alone is the
measure.

Level metrics all read `pred_bg = f_inv(median)`, asserted inside the physical
range on entry. The exception is excursion detection, below.

The CSV is wider than the table. The nocturnal duplicates and the DILATE
shape/TDI split are computed and logged but not displayed; the two log-σ appear in
the per-step training log rather than the validation CSV.

### Band-edge detection

Hypo and hyper detection key off the **band edges**, not the median. The hypo
alarm reads the `HYPO_ALARM_QUANTILE_TAU` lower edge and fires when it drops
below `BG_HYPO_THRESHOLD`; the hyper alarm reads the `HYPER_ALARM_QUANTILE_TAU`
upper edge and fires when it rises above `BG_HYPER_THRESHOLD`. Both taus are
selected from `QUANTILE_LEVELS` by value, never by a bare index. Reading an
envelope rather than a point estimate is the clinically conservative call.

Recall is strict. Precision forgives a false alarm whose edge sits within
`EXCURSION_PRECISION_TOLERANCE_MGDL` of the true value, so sensor noise near a
threshold does not deflate it; those rows carry a `±k` suffix. Setting the
tolerance to zero recovers the plain confusion matrix.

Per-horizon targets decline with horizon, because near-term detection is largely
fixed by insulin on board while detection at two hours is information-limited.
The schedule lives in `train.py` as display-only constants; it colours rows and
never touches the loss, the CSV or checkpoint selection.

### Rate-of-change rows

`roc_corr`, `roc_rmse` and `trend_gain_beta` are computed on the **per-patch**
30-minute ΔBG, not the per-5-minute one, because the observed CGM's 5-minute
difference is dominated by sensor noise. `trend_amp_ratio`, the ratio of
predicted to true ΔBG standard deviation, isolates the amplitude axis that the
regression slope conflates with direction; it falls toward 0 when the forecast
collapses to a flat line. `bg_curve_corr` is anchor-relative — it correlates
`pred − anchor` against `true − anchor` — so it scores curve shape rather than
trivial level agreement.

The excursion-amplitude block is the peak-localised companion: it measures
forecast against true amplitude at each window's true peak, where damping is most
visible, along with over- and under-shoot fractions.

### Probes

**Counterfactual.** Perturbs the doses announced over the horizon against a baseline forecast and checks the response is physiologically right:
carbohydrate must raise glucose, insulin must lower it, and a dose sweep must move
it monotonically. This is what makes the always-on what-if path trustworthy.
Diagnostic only.

Each dose-response row carries the simulator's own answer beside the model's.
`sim_dose_reference.py` injects the same two doses into a deep copy of the
simulator at 240 cache-row boundaries, behaviour off, against an undosed twin
carrying identical noise; it divides the difference at 120 minutes by the dose's
logged curve mass inside the horizon, as the probe does (mg/dL per gram; insulin
per unit times ICR), and writes the median with its 10th and 90th
percentiles to `sim_dose_reference.json`, stamped with the T1DMSIM commit it was
measured on. The table reads every `ref` from that file and prints `ref unknown`
where the file is absent. The same script measures the noise-free expected tail's
roughness — the four arms run with the simulator's generator replaced by one whose
normal draws are their own mean — and `median_roughness` and its far-patch
companion are targeted at that figure rather than a fixed bar. Regenerate it after
any T1DMSIM change:

```bash
python sim_dose_reference.py --rows 240 --workers 8
```

The probe reports no rescue share. Its baseline is the model's own undosed
forecast, so the denominator would be the windows the model predicts will go low
rather than the windows that do; the paired-arm reading below is the rescue
metric, and it is the only one.

**Conformal coverage.** Fits on a deterministic 60 % of the collected validation
windows and measures excursion-peak coverage on the disjoint 40 %, reporting raw
against calibrated with the mean band width that bought each. The fit is
region-binned, and it is measured against the raw fan on the same windows in the
same call, so the two are never compared across runs. The validation sample is
small, so the figures are directional; the deployable correction is fit after
training by `calibrate_conformal.py`.

### Tail-arm breakdown

The same forecast forward is also reported by the tail arm each window's horizon
came from. `data.py` carries the arm index and that arm's two boundary doses —
intended bolus in U, logged carbohydrate in g, zero where the arm has neither —
through `_build_sample` and `collate_fn`. A window with no cache row behind it
carries arm `-1` and joins no group.

Eighteen groups: the four arms, then the two bolus-carrying arms split by
intended bolus over `0.5–2 / 2–6 / 6–12 / 12–20 U`, then the two carb-carrying
arms split by logged grams over `5–15 / 15–40 / 40–120 g`. Each group reports its
window count, RMSE at 30 / 60 / 120 min, `median_roughness` and
`median_roughness_far` exactly as the headline computes them, the same two
statistics of the true target trajectory in risk space both raw and under a
3-point moving average, 90 % coverage and band width at 120 min, the share of
windows whose true tail drops below 40 mg/dL, and mean true BG at 120 min. The
truth's own roughness sits beside the model's because the target is noisy CGM:
its figure is the floor the model's is read against. The columns are
`arm_<group>_<metric>` in the CSV and in `val_history`, and the table prints one
row per populated group after the existing sections.

**Rescue.** Beside the breakdown, two paired readings that no probe dose enters —
the suite's only rescue figures. Over up to `VALIDATION_PROBE_N_PATIENTS`
validation rows, the `none` sample of a row is built alongside its dosed twin —
`carbs` for the low side, `bolus` for the high — and the two share context and
width, so only the boundary dose differs. Of the rows whose `none` tail crosses
the threshold past the 30-minute rescue lag, each side reports the share whose
dosed tail does not: low is `< BG_HYPO_THRESHOLD` rescued by carbohydrate, high is
`> BG_HYPER_THRESHOLD` rescued by the bolus. Both are measured once off the truth
and once off the model's own two median forecasts, so the simulator's own share is
the stated reference on the same rows. Each share carries its own conditioning
count, since the four conditions select different rows.


## Conformal calibration

The quantile bands are well-shaped but over-confident at excursions, and
asymmetrically so — realized glucose escapes the lower edge more than the upper.
Split-conformal recalibration corrects coverage after the fact without disturbing
the point forecast. The layer is pure numpy, runs entirely in mg/dL downstream of
the inverse transform, and never enters the loss or the model.
`SPEC/inference.md` §8.4 specifies the apply and the fit, including the side-aware
order statistic and the exchangeability requirement; this repository implements
them in `conformal.py` and does not restate them.

`conformal.py` fits one correction over the whole calibration set — a marginal
one, valid on average. `mondrian.py` re-fits it once per **region bin**, so
coverage is restored conditional on the regime rather than only on average. The
region is a property of the window, read from where the forecast is heading: the
median line's mean over the final patch. `REGION_EDGES` places its single edge in
the euglycaemic band and deliberately not at a clinical threshold, which would
split the windows that decide the alarm across two separately-fit corrections and
starve the low bin. Because the median is held fixed, a window's bin is the same
before and after correction, so the binning needs no second pass.

A bin whose calibration count falls below `MIN_N_OWN_FIT` takes the marginal
delta, and the fit records that it did: below that count the extreme level's own
offset **is** its most extreme residual, an estimate that moves with a single
outlier. Every bin reports its `n`, its distinct-patient count and its mean band
width beside its coverage.

`calibrate_conformal.py` fits the forecast band's correction on the disjoint
reserved partition and stores it in the checkpoint as `ckpt['conformal_delta']`;
that one is valid for the simulator path only. The real-data harness re-fits **per cohort** from each cohort's own
calibration split, and the export path ships none.


## Report metric basis

The report suite scores two bases, and they are not interchangeable.

**Median line** — the point forecast `f_inv(median)`. This is what published
forecasters report, so it is the basis for every peer comparison and for
checkpoint-selection scalars.

**Band-scored** — the truth projected onto the inner band,
`clip(true, q[METRIC_BAND_TAU_LO], q[METRIC_BAND_TAU_HI])`. A level error becomes
the distance to the nearer edge, and zero wherever the truth lies inside the
band. This describes band geometry. It is not comparable to a point forecast: it
is bounded above by the median-line error and tends to zero as the band widens,
which also means it cannot order checkpoints.

Every emitted record names its basis. A degenerate band reproduces the
median-line numbers exactly. Persistence carries no band, so the skill baseline
stays a point forecast under both. Two band diagnostics sit beside the headline
block per horizon: realized coverage of the band, and its mean width in mg/dL.


## Normalization statistics

Three channels, one file — `normalization_stats.json`, a `{mean, std}` pair each
for `bg_absolute`, `carb_intake` and `insulin_combined`.
Glucose statistics live in **risk space** and the other two in **log1p space**,
so a consumer must apply the same forward transform before normalizing and the
same inverse after denormalizing. `bg_masked` has no entry, being a bit rather
than a signal.

The statistics can come from `python normalization.py`, which simulates a pool of
independent patients and accumulates with Welford's algorithm, or from
`T1DMSIM/cache_simulator.py`, which emits them beside `meta.json` when a cache is
built. Both produce the same three pairs in the same space.

The pool must match the distribution the model actually trains on — the same
skill mix and the same post-warmup window. Fitting on a different distribution
silently mis-scales every input. `normalization.py` draws seeds
`master_seed + 1_000_000 + i` while training hashes its patient seeds over the
full 63-bit space, so the two are not disjoint *ranges* — a collision is merely
astronomically unlikely, which is what keeps the fit clear of training samples.

The stored pairs are a function of the Kovatchev constants, of
`RISK_SPACE_CHANNELS` and of the membership of `SPARSE_LOG1P_CHANNELS`: change any
of the three and the file on disk describes a space the transforms no longer
produce.


## Simulator cache

The simulator is a Python loop and is the dominant per-batch cost, so on a fast
GPU it starves the device. `T1DMSIM/cache_simulator.py` pre-generates a pool of
post-warmup trajectories once; `T1DMDataset(cache_path=...)` then reads rows
instead of simulating. No pool ships with this repository; each is built locally,
and the build writes a `DATASET.md` into the pool directory recording that pool's
geometry, glycemic mix and per-channel storage. The pools T1DMSIM published
before the counterfactual tails are rejected by the loader.

**Row geometry (`SPEC/cache.md`).** A row is `context_steps` of behaviour-on
context ending at a boundary, then four behaviour-off continuations of
`tail_steps` — the arms `none`, `bolus`, `carbs`, `bolus_carbs`, in that frozen
order. A sample draws one arm, appends its tail to the context, and crops its
context from the right end, so the horizon's announced doses and its ground-truth
glucose always come from the same arm. The same row builder serves the on-the-fly
path through `data.simulate_row`, so the two cannot drift.

**Layout.** One file per context channel under `<out_dir>/`, one
`tail_<channel>.b2nd` of shape `(pool_size, 4, tail_steps)` beside it, the raw
`icr.npy` and `skills.npy`, a `normalization_stats.json` fitted over context and
tails alike, and a `meta.json` written last as the completion sentinel.
`meta.json` names the `cache_format`; only `'blosc2-ndarray-v5'` is read.

**Build.** Workers stage rows into per-channel `.npy` memmaps inside
`<out_dir>.partial/`, keeping parent RAM near zero; a single-threaded pass then
transcodes each channel to compressed `.b2nd` and deletes its staging file. The
transcode is deliberately separate from the fan-out, because out-of-order writes
into a compressed array would force a decompress–modify–recompress per row. The
directory is renamed into place only after every channel has flushed, so a
crashed build is never loadable.

**Validation on load.** `T1DMDataset.__init__` checks the cache format, the
channel list, the tail geometry and its arm order, the warmup hours, `dt_minutes`
and the uniform-sample probability against the runtime config, and raises rather
than train on divergent data. The geometry is read off the cache's own keys, never
compared against a simulated-hours scalar the reader holds. The per-channel shape check against
`pool_size × n_timesteps` happens later, in `_load_cache`, on the first row read
inside a DataLoader worker — the open is deliberately lazy so open cache handles
are not pickled across the fork. The generation parameters under
`params` — hypoglycemia oversampling and the seed salt — are **not**
checked at all, so two pools with different glycemic mixes are both accepted.

**Compression.** Each `.b2nd` is chunked `(rows_per_chunk, T)` with byte-shuffle
and zstd. Byte-shuffle groups each float's high-entropy mantissa bytes apart from
its low-entropy exponent bytes, which compresses far better than raw IEEE-754
layout. On a million-row pool this runs about 1.3–1.7×
on the dense physiologic channels and 27–539× on the near-constant ones, for
roughly 2.4× over the pool as a whole; each pool's `DATASET.md` carries its own
measured per-channel ratios. Smaller chunks waste fewer decompressed bytes per
single-row read but give zstd a smaller window; at the default 32 rows per chunk a
chunk is `32 × n_timesteps × 4 B`, about 258 KB per channel at 2016 steps.

**Resident memory.** Nothing is mapped. Each channel is opened for ordinary file
I/O and a read decompresses one chunk per channel into a fresh array, so nothing
accumulates in the process; the compressed bytes stay in kernel page cache, shared
between DataLoader workers and reclaimed under pressure. Mapping a `.b2nd` instead
would make each touched chunk's compressed pages resident in every worker that
read it, with no way to release them — blosc2 exposes no mapping to `madvise` — so
random access over a large pool would drive the resident set toward the pool's
whole compressed footprint.

**Bolus-only cap (experimental, off by default).** `MAX_BOLUS_ONLY_U` /
`--max-bolus-only-u U`: a training sample drawing the `bolus` arm from a row whose
intended boundary bolus exceeds `U` redraws its arm uniformly over the other
three. `bolus_carbs` is not capped. The redraw spends its own RNG substream and is
entered only when it fires, so an unset cap leaves the draw bit-identical. The
validation and calibration slabs refuse the setting, so a capped and an uncapped
run are scored on the same windows. The value is recorded in the checkpoint's
`training_config` and in `logs/resolved_config.json`.

**What a reuse repeats.** The index maps to a row by `patient_seed % slab_size`
within the partition's disjoint slab. The window origin is pinned to the row's
boundary, so a reused row varies only in its arm and its context width — 4 × 169
= 676 windows — and its target BG is one of that row's four tails. Values are stored float32,
below the simulator's own noise floor. When the pool is smaller than the number
of samples the run will draw, the dataset prints a one-line reuse factor at
construction.


## Inference and export

All three inference modes live in `inference.py`, and `SPEC/inference.md` §9
specifies the recipes they implement.

**Standard.** `predict` runs one forward and forecasts the trailing
`PREDICTION_PATCHES` patches. The horizon patches carry a zeroed glucose slot, an
announced `bg_masked` bit, and either the announced plan or the zero-dose
baseline in the two plan slots. A context patch that arrives flagged `bg_masked`
passes through as a CGM gap; `_assert_mask_announced` checks the bit before every
forward and refuses a window whose last context patch is flagged, since the
anchor is read off it. `predict` accepts an optional conformal correction,
applied to the bands with the median untouched.

The zero-dose baseline is `normalize(0)` per channel, **not** a literal `z = 0`.
A literal zero decodes through the sparse log1p inverse to a phantom dose, which
would corrupt a no-dose forecast.

**What-if.** The same forward pass with different values in the two plan slots.
A baseline is simply another call.

**Rolling.** Re-feed is glucose-only: the median goes through the inverse
transform to mg/dL, then back through normalization into the new context patches'
glucose slot, whose `bg_masked` bit is cleared — those patches are visible now.
The plan slots come from the caller's callback, or the zero-dose baseline. The
context slides forward and drops its oldest patches at `MAX_CONTEXT_PATCHES`. Each
level's accumulated band offset carries into the next roll and composes with that
roll's own spread in quadrature, so the envelope grows like the square root of the
roll count rather than resetting at each seam. `normalization_stats` is
required; without it the re-normalization cannot be computed.

**Export.** The exported graph runs the forecast. `exporters/modified_forward.py`
takes two inputs, `patches` and the attention mask, the latter an external
additive float struct at a fixed `T` with `NEG_FILL = -30000.0`, built from the
training-time mask rule with the horizon and any flagged context gap masked; and
it cuts the graph at `head_raw` `(B, P, S, 1 + 2·N_SPREADS)` so everything
downstream of it — the anchor, the assembly, the decode — is the consumer's.
`NEG_FILL` rather than `-inf` keeps an fp16 NPU softmax finite, and underflows to
the same zero in fp32. Beside `head_raw` and the time probe's logits the graph
emits `hidden`, the final-normed hidden state of every patch, and the export writes
`bg_head`'s weights, `step_weight` and the `spread_growth` table out with it — together they let a consumer
take the last `P + 1` rows of `hidden` as the nodes, apply `step_weight`, re-run the
head outside the graph, and adapt it on the node states without re-exporting.
The descriptor is `schema_version` 2 and names `SPLINE_NODES = P + 1` and the
spread growth; `load_model` refuses a checkpoint whose `arch_version` differs
from `config.ARCH_VERSION`. Each engine module checks on host that the modified
forward matches the stock forward's `head_raw` for a plain forecast and for a
window with a gap patch in its context.


## Parameter count

The count is computed from the architecture, never targeted. Per block it is
dominated by the FFN at `3 · D_MODEL · FFN_DIM` and attention at `4 · D_MODEL²`;
the norms are negligible. Multiply by `N_LAYERS` and add the patch embedding and
the two heads. The glucose head is applied per step with shared weights, so the
horizon length enters the count only through `step_weight`, at
`P · PATCH_SIZE · (P + 1)`, and `spread_growth`, at `(P + 1) · 2 · N_SPREADS`.

`resize_model.py` with no flags instantiates the model on the `meta` device and
prints the current architecture and its exact count.

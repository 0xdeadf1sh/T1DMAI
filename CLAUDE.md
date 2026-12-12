# polyphemus-ai — Agent Instructions

## Quick start

```bash
pip install -r requirements.txt         # torch, numpy, blosc2, numba, matplotlib, pygame, pytest
python normalization.py                 # must run once before training (or --from-cache DIR)
python train.py                         # train
python -m pytest tests/ -v -s           # test (-s required: DUMP lines catch silent numerical bugs)
```

**Three environments, and `requirements.txt` must never name an export package.** `venv` is the
training one — training, inference, evaluation, GUI, tests. `.venv-export` is the export one:
`executorch==1.3.1` pins `torch>=2.12` and ships wheels for CPython 3.10–3.13 only, which the
training venv's interpreter and torch do not satisfy. `requirements-export.txt` pins it, restricted
to what `exporters/executorch_xnnpack.py`'s import closure actually needs (`executorch`, its
companion `torchao`, `torch`, `numpy`, and `blosc2` for the `polyphemus_sim.cache_simulator` import
`config.py` makes). Nothing under `exporters/` imports `executorch` at module load, so the
descriptor emitter and `rust_golden.py` import fine under `venv`; only the lowering and the `.pte`
run need `.venv-export`.

```bash
python3.11 -m venv .venv-export
.venv-export/bin/pip install -r requirements-export.txt
.venv-export/bin/python -m exporters.executorch_xnnpack --checkpoint <ckpt> --out-dir exported
```

`.venv-zoo` (`requirements-zoo.txt`) is `venv` plus `chronos-forecasting`, `timesfm[xreg]` and
`timestral` (git-pinned); `zoo/foundation.py` registers `chronos2` / `timesfm25` /
`timestral_{5m,28m,123m,209m}` only where those import. On the blind track (`Forecaster.causal`,
set by `zoo.run.fit_or_load`) Chronos-2 and Timestral read past doses only and TimesFM glucose
only; on the given track zone doses are known-future covariates.

`polyphemus_sim` is a symlink to the sibling checkout and `import config` needs it — config reads
`SIMULATOR_WARMUP_HOURS` and `EVENT_CHANNELS` from `polyphemus_sim.simulator` rather than restating
them.

**Config is a single plain file.** `config.py` is a plain file, not a symlink, and there is no
JSON config tier. Every training value lives there — `BATCH_SIZE = 512`, `NUM_WORKERS = 8`, the
Muon/AdamW LRs, `LR_MIN_RATIO`, `PATIENT_UNIFORM_SAMPLE_PROB = 0.0`, `PREDICTION_HORIZON_HOURS`,
and the mask-sampler constants. Edit `config.py` directly, or `resize_model.py` for the
architecture knobs.

The Kovatchev risk transform bakes the clinical hypo>hyper asymmetry into the loss geometry itself
(equal risk-distance is a larger danger at low BG), so there is no focal or composite hypo-weighting
term. Checkpoint selection is `val_loss_total` alone; the counterfactual probe is diagnostic and
never feeds the loss or selection.

## Three spaces and the only two bridges

The whole pipeline lives in exactly three spaces, crossed by exactly two bridge pairs. Mixing them is the highest-severity bug class — track which space every tensor is in.

| space | sole-legal representation |
|---|---|
| (a) normalized z-space | model **inputs** — the `CHANNEL_NAMES` signals via `normalization_stats`; the bg input is `z(f(bg))`, Kovatchev risk THEN z-score. The trailing `bg_masked` feat is a bit and belongs to no space: it carries no statistics. |
| (b) mg/dL physical | `anchor_bg`, the true-BG target, **all** clinical metrics, every array crossing `metrics/scoring.py`'s and `mondrian.py`'s boundary, the GUI |
| (c) risk space | model bg **input** (`f(bg)`, before the z-score) and head **outputs** (quantiles, median), the loss terms, the f-transformed target |

- `normalize`/`denormalize` (in `normalization.py`) is the **only** (a)↔(b) crossing. For the bg channel that "physical" side is risk space: `normalize` applies `kovatchev_f_np` to bg BEFORE the z-score (via `RISK_SPACE_CHANNELS`, which always contains `bg_absolute`), and `denormalize` inverts z THEN `f_inv`. Inputs AND outputs are therefore risk-space — the model never sees raw-mg/dL bg.
- `utils.kovatchev_f` / `utils.kovatchev_f_inv` is the **only** (b)↔(c) crossing. (Kovatchev risk transform, anchored to the `[40, 400]` mg/dL device range: `_KOVATCHEV_SCALE`, `_KOVATCHEV_POWER`, `_KOVATCHEV_OFFSET` at the top of `utils.py`, solved so `f(40) = −√10` and `f(400) = +√10`, i.e. the risk `10·f²` saturates at 100 at both rails; verify the constants against a reference in a unit test.)
- `f` on the bg INPUT happens inside `normalize`/`_forward_transform` (once per channel gather); `f` on the TARGET happens exactly once (top of `risk_total_loss`); `f(anchor_bg)` inside `assemble_quantiles` is a separate legitimate call on a different tensor. No op crosses any other way.
- **`f`-guard split.** The `[40, 400]` Kovatchev anchors and the physical clamp `[BG_CLAMP_MIN, BG_CLAMP_MAX] = [1, 400]` are separate quantities. The clamp is wider below the anchors, so the realised risk range `[f(1), f(400)] = [−12.3053, +3.1623]` is asymmetric — that is the anchoring working, not a defect; do not "correct" it by moving an anchor. `kovatchev_f(g)` carries a **hard** `assert (g >= BG_CLAMP_MIN - 1e-3).all()` — the PHYSICAL-FLOOR GUARD; reserve it for controlled callers that must never carry z-space (`f(anchor_bg)`, re-f of an inverted value). It fires on the batch MINIMUM, so a z-space or risk-space batch trips it there; a single hyperglycaemic value re-`f`'d clears the floor (`f(300) = +2.36 > 1.0`) and does not. `kovatchev_f` itself does **not** clamp — it asserts the floor and warns above the ceiling. The physical `g.clamp(BG_CLAMP_MIN, BG_CLAMP_MAX)` before `f` lives in `kovatchev_f_target(g)` (TARGET path only, warn if it clamps beyond a small tolerance — a rare backstop, since the target is the raw post-noise `bg_observed`, provably cache mg/dL) and in `kovatchev_f_np(g)`, the NumPy INPUT-path sibling used by the bg-input transform inside `normalize` and by the stat fit. `kovatchev_f_inv(r)` scrubs non-finite input, clamps the **risk input** to `[f(BG_CLAMP_MIN), f(BG_CLAMP_MAX)]`, forms the base, `exp`s, then clamps the output to `[BG_CLAMP_MIN, BG_CLAMP_MAX]` — killing both the negative-base NaN and the fp32 exp overflow. `kovatchev_f_inv_np` mirrors it exactly.
- `f` is **never** differentiated: targets and `anchor_bg` are constants; `anchor_bg` is `.detach()`'d before `f` inside `model.forward`. `utils` imports `BG_CLAMP_MIN/MAX` from `polyphemus_sim.simulator` — never restate them.
- `metrics/scoring.py` re-runs the same tripwire (`_assert_mgdl`) at every public entry point, so a risk-space fan handed to a scoring rule trips loudly instead of producing a plausible number.
- **No input smoother — raw post-noise signals (a-space precondition).** There is no causal smoother anywhere in the pipeline, and scipy is not a dependency. Every signal channel (bg, carb, insulin) enters normalization as the RAW simulator-final post-noise series: bg is only clamped to the physical `[BG_CLAMP_MIN, BG_CLAMP_MAX]` (via `kovatchev_f_np`'s internal clamp — the clamp, not the `[40, 400]` anchors), and the sparse channels are floored at 0 by the log1p `max(x, 0)`. The SAME raw bg is the model input, the forecast target, AND the anchor — there is no input/target asymmetry. Deployment realism is intrinsic: the live CGM stream is consumed as-is, and train↔inference share one distribution since the autoregressive roll re-feeds the model's own raw output.

## The forecast objective

**The model forecasts, and nothing else.** A window is `n_ctx` context patches followed by
`PREDICTION_PATCHES` horizon patches. The horizon withholds bg (feat 0) and carries the
`bg_masked` bit; carb and insulin keep their true (training) or announced (inference) values
there, or `zero_dose_fill` under the blind policy. The head emits a quantile fan for every
horizon patch.

- **The horizon is the window's last `PREDICTION_PATCHES` patches, always.** `data.mask_horizon`
  writes it (bg zeroed, bit set, doses blinded on request); the collate left-pads, so the horizon
  is the trailing slice of every batch row whatever its `n_ctx`.
- **The anchor is one value per window:** the last step of the last context patch
  (`data.anchor_step`), raw mg/dL, reaching the model as `(B,)`. That patch is always visible.
- **The `bg_masked` bit also marks a CGM gap in the context** (training windows, finetune
  windows, the app). A gap patch withholds bg, keeps its logged doses under every policy, is
  blocked from visible rows by the attention mask, and has no head row. The attention mask is
  built from the bit (`data._pad_and_mask`, `inference._assert_mask_announced`), never from
  position.
- **Training windows carry synthetic gaps.** `data.sample_gap_patches` draws them per
  `config.AUG_GAP_*` (30% of windows, 1–3 spans, log-uniform 1–72 patches, half ending within
  `AUG_GAP_NEAR_ANCHOR_LEAD` patches of the anchor patch) on the `train` slab and in
  `FinetuneTrainDataset`, each off its own substream; finetune's join the real ones. `val` and
  `cal` stay gap-free; `validate.py --gap` scores one fixed `data.GAP_SCENARIOS` span instead.
  The gap patches never include the anchor patch.
- **`d` is the horizon patch number, `1..PREDICTION_PATCHES`** — `@30/@60/@90/@120` min. Every
  fan metric bins on it.
- **Nothing pooled over `d` is a selection metric.** `metrics/scoring.py` stamps every pooled
  figure with `POOLED_NOT_COMPARABLE`.

## Architecture gotchas

- **Capacity.** `D_MODEL = 16`, `N_LAYERS = 16`, `N_HEADS = 1`, `FFN_DIM = 1×D_MODEL`,
  `BG_HEAD_HIDDEN = 1×D_MODEL` — 31,977 parameters under `events` at a 2 h horizon and one buffer,
  `spread_tie_beta`. `ARCH_VERSION = 'risk-v7'`. Don't bake those numbers into other code or comments: `resize_model.py`
  rewrites them, preserving `HEAD_DIM = D_MODEL // N_HEADS` and the symbolic `FFN_DIM = k·D_MODEL` /
  `BG_HEAD_HIDDEN = k·D_MODEL` relations.
- **Patch = 6 timesteps = 30 min.** Patches are the attention/loss unit; the BG head emits
  `PATCH_SIZE` timesteps per horizon patch.
- **Combined insulin = basal + bolus.** The simulator provides them separately; always sum.
- **Two input layouts, one per checkpoint.** `--inputs curves|events` on `train.py` and
  `finetune.py`; `config.INPUT_LAYOUTS` lists each layout's normalized channels and
  `config.set_input_layout` derives `N_INPUT_FEATURES`, `PATCH_DIM`, `MASKABLE_FEATS` and
  `CHANNEL_TO_FEAT` from it. The flag travels as the `POLYPHEMUS_INPUT_LAYOUT` env var, which `config`
  reads at import, so DataLoader workers bind the same layout; with neither, `config.INPUT_LAYOUT_DEFAULT`
  holds. The bullets below describe
  `curves`. `events` is `[bg_absolute, *polyphemus_sim.simulator.EVENT_CHANNELS, bg_masked]` — 10
  features, `PATCH_DIM` 60: each dose at its onset step (`carb_g`, `bolus_u`, `basal_u`,
  log1p + z) with its descriptors (`carb_gi`, `*_peak_min`, `*_dur_h`) as
  `ln(x / ref)` on a dosed step and 0 elsewhere (`normalization.LOG_RATIO_REFS`, fixed mean 0 /
  std 1, no inverse — `denormalize` raises). Its statistics are the cache's
  `normalization_stats_events.json` (`cache_simulator.py --events`, or `finetune_data.py build`,
  whose cache holds both layouts); there is no on-the-fly fit. A checkpoint is stamped
  `input_layout`; a mismatch with `--inputs` exits. Under `events` the counterfactual probe is
  skipped (its arms add curves), and a phone subject whose index entry lacks `events: True`
  (converted before `polyphemus_converter.py` wrote point events) is refused. The exporter takes
  either layout, but `exporters.modified_forward.load_model` refuses a checkpoint whose layout
  differs from the one `config` bound at import — export under `POLYPHEMUS_INPUT_LAYOUT`, which
  `deploy_model.sh` reads off the checkpoint. The descriptor's `inputs` block (layout,
  `masked_channel_policy`, per-channel transform and `ref`) is what Polyphemus's `preproc.rs`
  builds the patch row from; `rust_golden.py` on an events checkpoint also writes the
  `dose_events` fixture that pins the app's `curve.rs::point_dose` / `event_channels` to
  `polyphemus_converter.record_events`.
- **Blind policy is a flag, not a fork.** `config.BLIND` / `--blind` on `train.py` and `finetune.py`:
  the horizon withholds its doses too, at `data.zero_dose_fill` (`normalize(0)`, never
  `z = 0`), in every sample the datasets build (`data`/`finetune_data` `blind`), so training,
  validation and the rescue probe share it; a context gap patch keeps its logged doses; the
  counterfactual probe is skipped. Logs and checkpoints go to the same `checkpoints/` / `logs/`;
  the policy lives only in the `masked_channel_policy` stamp, which resume, fine-tune,
  `validate.py`, `calibrate_conformal.py` and the exporter's descriptor all read.
- **4 input features — the FROZEN index map (`curves`).** `[bg_absolute, carb_intake,
  insulin_combined, bg_masked]`, `N_INPUT_FEATURES = 4`, `PATCH_DIM = PATCH_SIZE × N_INPUT_FEATURES =
  24`, **step-major**, so a feature's columns are the stride `[:, f::N_INPUT_FEATURES]`. There are no
  temporal sin/cos features and no `TEMPORAL_FEAT_START`.
  - **feat 0** `bg_absolute` is the SOLE risk-space input: `z(f(bg))`, handled entirely inside
    `normalize`/`_forward_transform` via `RISK_SPACE_CHANNELS`. carb and insulin keep log1p+z.
  - **feats 1-2** carry what the PATIENT recorded — guessed grams at a guessed GI, and the dose
    injected before the site-quality factor — never the physiology (`SPEC/cache.md` §4).
  - **feat 3** `bg_masked` is a per-PATCH **bit** written into all `PATCH_SIZE` of that patch's
    step-major columns. It carries no normalization statistics — no mean, no std, no log1p — so
    `CHANNEL_NAMES` has THREE entries while `N_INPUT_FEATURES` is 4. `data.BG_MASKED_FEAT =
    len(CHANNEL_NAMES)` derives the index; never assert the two counts equal. The masked set is
    ANNOUNCED rather than inferred because a context gap is not positional and `z = 0` in a withheld bg
    slot decodes to an ordinary reading (~142 mg/dL on the balanced pool), not a sentinel. The bit
    must never sit outside the step-major block — `PATCH_DIM` and the stride idiom both depend on it.
  - `NON_MASKABLE_FEATS = (0,)`; `MASKABLE_FEATS = (1, 2)`; feat 3 is in neither, being written
    from the sampled mask rather than from a signal. `CHANNEL_TO_FEAT = {0: 1, 1: 2}` is the
    single output-channel → input-feat mapping, consumed by BOTH `data.py`'s announced-dose write and
    `inference.py`'s override-write — never two independent `+offset` literals.
  - Feats 1–2 are **plan** channels: nothing but what the patient announced is ever written into
    them, masked patches included. There is no conditioned/unconditioned dichotomy and no reveal.
- **Forward signature (FROZEN): `forward(patches, attn_mask, anchor_bg, return_time=False)
  -> (q_tau, median)`.**
  - `patches` `(B, T, PATCH_DIM)`; `T <= MAX_SEQ_LEN` and is never asserted equal to it — the collate
    left-pads to the BATCH maximum, so `T` varies batch to batch.
  - `attn_mask` `(T, T)` or `(B, T, T)` **bool**, True = attend.
  - `anchor_bg` `(B,)` mg/dL, the last observed reading; the units tripwire reads it.
  - `q_tau` `(B, P, PATCH_SIZE, N_QUANTILES)` risk space, ascending τ, `P = PREDICTION_PATCHES`;
    `median` `(B, P, PATCH_SIZE)` risk space, `== q_tau[..., QUANTILE_LEVELS.index(0.5)]`.
    `return_time=True` appends `time_pred` `(B, P, TIME_PROBE_N_BINS)`, or `None` when
    `TIME_PROBE_ENABLED` is False; `q_tau` and `median` are computed identically either way. There
    is no `return_trend` / `return_alarm` kwarg.
- **The head reads the trailing `PREDICTION_PATCHES` rows by slice.** Row `p` is horizon patch `p`
  for every batch row, because the collate left-pads; a right-padded batch would read padding.
- **The attention mask is bool and reaches SDPA as one.** `utils.create_attention_mask_from_visible(
  visible, is_pad)` is the general form, built in four load-bearing lines: visible→visible allowed
  (bidirectional among evidence), visible row→masked col **blocked** (evidence never reads a
  prediction), masked row→any real col allowed, pad rows and columns blocked except the diagonal (an
  all-False row is a softmax NaN). `create_attention_mask(n_context, n_prediction)` is the
  right-edge shim over it. Nothing is memoized — no cheap key identifies a masked set, and a memo on
  `(n_context, n_prediction)` hands one sample's mask to another with no shape error. `model.forward`
  gives a per-sample `(B, T, T)` mask its head axis with `unsqueeze(1)` → `(B, 1, T, T)`; passing it
  straight aligns `B` onto the head axis. No additive float mask is materialized on the eager path
  and nothing is built per layer. Print a small example before trusting it.
- **Position is RoPE alone.** `ROPE_BASE = 1000`; the cos/sin tables are built once per forward at
  the model level and shared across layers. QK-norm is KEPT — per-head RMSNorm on Q and K
  (`q_norm`/`k_norm`), applied BEFORE RoPE so the normalized norms are not undone by the rotation.
  There is no additive per-head distance bias on the logits.
- **Context window is variable 24–168 h** (`MIN_CONTEXT_PATCHES = 48`, `MAX_CONTEXT_PATCHES = 336` at 2 patches/hour, since `PATCH_SIZE = 6` makes one patch 30 min). Each training sample draws `n_ctx` uniformly in `[MIN, MAX]`; `collate_fn` left-pads to the batch maximum. The simulator's own ACF analysis in `polyphemus_sim/diff/README.md` §0.5 measures pooled-CGM ACF₀.₂ at 5.3 h, so the `MIN` sits far above the autocorrelation rather than being derived from it. The floor spans one full basal dose cycle — both analogues are injected on a fixed 24 h interval with no jitter (they differ in *action* duration, glargine 26 h / degludec 42 h, not in dosing). At inference time the model accepts any `n_ctx ≥ MIN_CONTEXT_PATCHES`.
- **No patient embedding.** The model is patient-agnostic — no learned patient identity vector and no `patient_seeds` argument to `model.forward()`. Patient identity is implicit in the context window. `compute_patient_seed` exists only as a deterministic key for picking simulator runs in `data.py`.
- **Unified day + night training.** One model covers both. A window may end at any patch-aligned position in the trajectory — there is no day/night band restriction and no time-of-day input feature; day vs night dynamics are learned from the glucose/carb/insulin trajectory shape alone. `PREDICTION_PATCHES = PREDICTION_HORIZON_HOURS × _PATCHES_PER_HOUR` is derived in `config.py`; change the hours, not the patch count.
- **No dynamics output channels.** There is no `N_OUTPUT_CHANNELS`, no per-channel head, no MDN, no IS/HGO/carb/insulin output, no `bg_delta` anywhere. The model emits a single BG quantile head.
- **Single BG quantile head in Kovatchev risk space.** `model.bg_head` is a 3-layer MLP
  (`Linear(D_MODEL, BG_HEAD_HIDDEN), SiLU, Linear, SiLU, Linear(BG_HEAD_HIDDEN,
  1 + 2·N_SPREADS)`, `N_SPREADS = 3`) run on every 5-minute STEP state, not on the patch
  state: `H = utils.step_states(x)` `(B, P, S, D_MODEL)` off the post-`final_norm`
  `x`, then `head_raw = bg_head(H)`.
  - **The step state is a LEARNED linear map over node tokens** — the last context patch and the
    `P` horizon patches, `x[:, T-P-1:]`. `model.step_weight` is a free `(P·S, P+1)` parameter
    (no row-sum or sign constraint), initialised at `utils.forecast_step_weights()`
    (`bspline_step_weights(P, True, False)`) with no RNG draw, and passed to
    `step_states(x, self.step_weight)`. It is 2-D but NOT a Muon matrix:
    `_build_optimizers` puts it in its own AdamW group at weight decay 0 (Muon would
    orthogonalise it; decay pulls it to zero, not to the spline). EMA covers it; LoRA freezes
    it. `training_log.csv` carries `step_w_drift` (`‖W − W₀‖_F`) and `step_w_rowsum_dev`
    (`utils.step_weight_departure`). The head file ships it after the MLP's tensors, and the
    descriptor's `head.decoder` is `learned-step-weights` — a consumer must read it, never
    rebuild the spline.
  - **Assembly.** `head_raw (B, P, S, 1 + 2·N_SPREADS)` goes to
    `utils.assemble_quantiles`: col 0 = median
    delta; cols 1..3 = the `τ>.5` spreads (nearest→far .75/.9/.95); cols 4..6 = the `τ<.5` spreads
    (.25/.1/.05). `anchor = f(anchor_bg).detach()`; `spread = horizon_mean(softplus(raw) +
    BG_QUANTILE_SPREAD_MIN)·g·(1 + β·|Δm|)`, `Δm` detached, `β` the model's `spread_tie_beta` buffer
    (from `SPREAD_TIE_BETA`), so the edges follow the median's shape and pinball sets only their
    width. `g` is `(P, S, 6)`, per level: `utils.spread_growth_table(model.spread_growth)` =
    `√d · lerp(softplus(knots))` with each level's horizon mean normalised to 1, `d` the steps from
    the origin. `model.spread_growth` is a free `(P+1, 6)` parameter, one knot per patch boundary,
    started where the table is `√d / mean √d` (`utils.spread_growth_init`, no RNG draw). Like
    `step_weight` it is 2-D but NOT a Muon matrix: it sits alone in the fourth AdamW group, zero
    decay. The head file ships the normalised table as its last tensor, `spread_growth`;
    `q(τ>.5) = m + hypot(c_up, cumsum(d+))`,
    `q(τ<.5) = m − hypot(c_dn, cumsum(d−))`; the fan is ascending by construction.
    `BG_HEAD_INIT_SCALE = 1e-2` with zero bias ⇒ small deltas ⇒ `median ≈ f(anchor_bg)` at init (the
    initial forecast is flat from the anchor). `QUANTILE_LEVELS = (.05,.1,.25,.5,.75,.9,.95)`,
    `N_QUANTILES = 7`. Output is RISK space; inference owns `f_inv → mg/dL`.
  - **A checkpoint without `spread_tie_beta` or `spread_growth` is refused.** Its strict load
    fails, and `exporters/modified_forward.load_model` asserts on both; the descriptor carries
    `constants.SPREAD_TIE_BETA` and `constants.SPREAD_GROWTH = "learned-step-table"`. A run
    trained with the fixed `√d` growth holds a scalar `spread_growth` marker: it fails the strict
    load on shape and the exporter refuses it.
  - **`carry_spread` is DEAD at runtime** (risk space, default 0.0) and **PER LEVEL**: six offsets
    in the spread columns' own layout, `[.75 .9 .95 | .25 .1 .05]`, `c_up`/`c_dn` above; a scalar
    widens all six alike. It seeds the cumulative-spread base on both sides of the median, and
    nothing outside `tests/test_utils.py` passes it: the sole non-test call site is `model.forward`,
    which takes the default. The rolling widening that needs this algebra lives in
    `inference.predict_rolling` (see *Rolling prediction BG fill*), which cannot reach the argument
    at all — the assembly runs inside `model.forward`, so by the time a caller holds a fan the fan
    is already built. The two pieces of algebra are duplicated of necessity: change the combine
    here and the rolling shift silently stops matching it. Two defects to keep out of either copy:
    one carry shared across the levels re-seeds every level from the outermost one's accumulation
    and flattens the fan into a slab one seam later, and ADDING the carry rather than composing it
    in quadrature is the perfectly-correlated bound — twice too wide by the fourth roll
    (`../polyphemus-common/SPEC/inference.md` §8.1, §9).
  - `assemble_quantiles` is the SINGLE chokepoint for the **median and the native fan**: training,
    `inference.predict` and `predict_rolling` all reach it through `model.forward`, so a change to
    the assembly propagates to all three identically. It is not the chokepoint for the rolling band carry,
    which is applied after the fact on the returned `q_tau`; and the export cuts the graph upstream
    of it, at `head_raw`.
- **Continuity is the step map's, not the assembly's.** The median is
  `m = f(anchor_bg) + head_raw[..., 0]`, assembled per (patch, step), so it cannot accumulate
  across patches.
- **No channel cross-attention.** Each transformer block is `temporal_attn(norm1) → FFN(norm2)` — **2 residual writes**, residual init rescale `base_std / sqrt(2·N_LAYERS)`.
- **fp32 everywhere.** No bf16 autocast anywhere — forward and loss are both fp32. RMSNorm and SwiGLU run native fp32. No gradient checkpointing — every block runs its forward once and keeps activations.

## Normalization pipeline (highest bug surface)

- **3 normalized channels.** `CHANNEL_NAMES = [bg_absolute, carb_intake, insulin_combined]`, and `N_CHANNELS == 3` is asserted at import. It is deliberately NOT tied to `config.N_INPUT_FEATURES = 4`: feat 3 is a mask bit, not a measured signal, and nothing in this module normalizes or denormalizes it.
- **Sparse channels** — `SPARSE_LOG1P_CHANNELS = {carb_intake, insulin_combined}` — use log1p: `normalized = (log1p(max(x,0)) - mean) / std`. Denormalize: `expm1(normalized * std + mean)` clamped ≥ 0.
- **BG channel** (`bg_absolute`) is in **Kovatchev risk space**: `normalized = (kovatchev_f_np(bg) - mean) / std` — the risk transform BEFORE the z-score. Denormalize: `kovatchev_f_inv(normalized * std + mean)`. `RISK_SPACE_CHANNELS = frozenset({"bg_absolute"})` is unconditional and is the single source of truth for which channel crosses (b)→(c) at normalize time. There is no raw-mg/dL input branch.
- **Inputs are RAW simulator post-noise channels** — `data['bg_observed']` (CGM sensor noise applied, not the clean `data['bg']`), `total_carb`, `total_insulin` — consumed directly, with NO smoothing (bg clamped to the physical range; the sparse channels floored at 0). The same raw bg is the model input, the forecast label and the anchor.
- `SPARSE_LOG1P_CHANNELS` and `RISK_SPACE_CHANNELS` are the single sources of truth. Every normalize/denormalize call site must consult them.
- **Stats fit in risk space (bg) / log1p space (sparse).** The fit runs each channel through `normalization._forward_transform` — no smoothing — then accumulates per-channel Welford stats, so the saved `mean`/`std` match exactly what `data.py` feeds the model. `_forward_transform` is a second copy of the branch `normalize` and `data._build_sample` inline, and the guarantee holds only while all three agree: change one, change them together. There is a **single** stats file, `NORM_STATS_FILE = "normalization_stats.json"`, carrying three keys, fitted over the context AND all four tails.
- **`load_normalization_stats` validates on the way in** and raises on a missing `CHANNEL_NAMES` entry, a non-finite mean/std, or `std <= 0`. Nothing downstream can distinguish a malformed file from a good one: a missing channel would reach `normalize` through a `.get` default and train an untrained channel, and `std = 0.0` divides by `0 + 1e-8` and scales its channel by ~1e8. Both train to completion behind a plausible validation table.
- **The file is per pool.** `bg_absolute.mean` moves with the pool's glycaemic mix and with the simulator (`blosc2-ndarray-v5` is UVA/Padova; a v4 pool's file does not describe it), so it must be reissued whenever `--cache-path` changes: `python normalization.py --from-cache <pool>` (exact against the pool's bytes) or a byte-copy of that pool's own `normalization_stats.json`. **Nothing checks it.** No non-test code path opens `<cache>/normalization_stats.json`; `train.py` loads whatever sits in the CWD; `inference.predict` (and `predict_what_if`, which delegates to it) and `predict_origin_hour` fall back to it silently. `predict_rolling` is the one entry point that refuses — it raises `ValueError` when `normalization_stats` is `None`. A three-key file from the wrong pool passes validation and yields a fully formed sample in a z-space that does not exist.
- **Regenerating stats is a precondition.** Trimming `CHANNEL_NAMES`, moving a channel between `SPARSE_LOG1P_CHANNELS` and `RISK_SPACE_CHANNELS`, or changing the clamp puts the file on disk in the wrong space. The pool's stats are regenerated with the pool by `polyphemus_sim/cache_simulator.py` alongside `meta.json`.
- **Transform sites — alter any channel's transform and audit every one.** `normalization.py` defines the `normalize` / `denormalize` pair. `denormalize` has exactly ONE non-test caller: `train.py`'s infill-window reconstruction, which takes the bg z-stack to mg/dL and then overwrites the masked slots with the raw targets. **Five sites re-implement the per-channel transform inline** against the same two frozensets rather than calling the pair — `metrics/core/run_eval.py._denorm_channel` (inverse); `data.py._build_sample`, `metrics/core/features.py.build_feature_stack` and `gui.py`'s `_normalize_channel_array` / `_normalize_channel` (forward). `utils.last_bg_mgdl_from_context` is the bg-only inverse (z-unscale → `kovatchev_f_inv_np`) every anchor read crosses, on the inference path and in the export self-check. `inference.py` calls `normalize` forward, owns the risk→mg/dL step through `kovatchev_f_inv`, and inlines the bg z-score for the rolling re-feed; `gui.py` and `metrics/core/report.py` get their mg/dL through `inference.py` and denormalize nothing themselves, and `metrics/core/figures.py` is handed mg/dL arrays by `report.py` — it touches neither transform nor `inference`.

## Training invariants

- **fp32 everywhere.** Forward and loss are both fp32 — no autocast, no bf16, no gradient checkpointing. The isfinite / `_halve_optimizer_state` / `_maybe_restore_from_ema` resilience is kept verbatim (soft-DTW in fp32 can still Inf).
- **NaN propagation, not crash.** A non-finite intermediate must REACH train.py's isfinite / `_maybe_restore_from_ema` guard rather than abort the step inside a deep assert. (a) `dilate.py` keeps only pure SHAPE asserts, so a non-finite median/cost flows out to the loss. (b) `utils.kovatchev_f_inv` scrubs a non-finite risk input before the clamp so it can never silently emit NaN mg/dL. (c) `utils.ModelEMA.update` skips blending non-finite incoming weights per tensor, so a single NaN cannot permanently poison the shadow. (d) train.py's resilience guard wraps forward + loss + backward together.
- **Live vs EMA weights**: training runs on live weights; validation runs under the EMA shadow (`ModelEMA.apply_to(model)`). The shadow updates only on accepted steps. **The two Kendall-Gal log-variance parameters are EMA-EXCLUDED** structurally — they live on a separate `KendallGalWeighting` module that is never passed to `ModelEMA` (train.py wraps only `model`); there is no name filter in `ModelEMA.__init__`, whose signature is `(model, decay)`.
- **Loss = `risk_loss.risk_total_loss(q_tau, median, true_bg_mgdl, weighting)`** (soft-DTW DP in `dilate.py`). The target is f-transformed exactly once, at the top: `y_risk = kovatchev_f_target(true_bg_mgdl)`, shared by every term.
  - **`L_Q` (pinball)** over all `(patch, step, τ)`: `mean rho_τ(y_risk, q_tau)`, `rho_τ(a,b) = (a-b)·(τ − 1[a<b])`. There is no per-`d` reweighting. τ=0.5 is kept as the pointwise level anchor.
  - **`L_D` (DILATE on the median only), one call per batch** over the horizon, `(B, P·PATCH_SIZE)` **C-contiguous patch-major** via `_to_patch_major`. Shape and TDI are each divided by `H = P·S`, so `L_D` is per step like MSE and `DILATE_ALPHA` weights one mixture at any horizon.
    - `L_D = DILATE_ALPHA·shape + (1−DILATE_ALPHA)·TDI`, passed **uncentred**. The **shape** term is a DIVERGENCE soft-DTW `sDTW(m,y) − 0.5·sDTW(m,m) − 0.5·sDTW(y,y)`. soft-DTW is **vectorized batched** (anti-diagonal, not a per-sample Python loop) with a max-subtraction-stabilized logsumexp softmin; cost = squared diff in risk space. **TDI** = `<A,Ω>` is the directional derivative of the soft-DTW value along `Ω`, by a one-sided finite difference `[sDTW(C+ε·Ω)−sDTW(C)]/ε` (`DILATE_TDI_FD_EPS`) — one extra `SoftDTWBatch` forward reusing the shape `sDTW(C)`; the median gradient is the exact TDI gradient to `O(ε)`. `SoftDTWBatch` is the only custom `torch.autograd.Function`. `DILATE_GAMMA = 1.0` is a **softmin-softness knob, not an overflow guard**: the stabilized softmin is overflow-free in fp32 down to γ=1e-3, and soft-DTW is 1-homogeneous in `(cost, γ)`. `DILATE_ALPHA = 0.15` — the weight sits on TDI, since timing is the harder half to learn.
  - **`L_M` (MSE on the median)**: `mean over (patch, step) of (median − y_risk)²`. It shares DILATE's Kendall-Gal slot: `L_DR = (1 − MSE_ALPHA)·L_D + MSE_ALPHA·L_M`. `MSE_ALPHA = 0` skips the MSE; `= 1` skips the soft-DTW and logs `loss_D` as 0. The default 0.5 is constant over the run: DILATE alone is strongly concave at the flat median an untrained model emits, and degrades its own validation score once the median has shape.
  - **Kendall-Gal combine** (numerically safe form): `L_KG = 0.5·exp(−2·log_sigma_Q)·L_Q + log_sigma_Q + 0.5·exp(−2·log_sigma_D)·L_DR + log_sigma_D`. `log_sigma_Q`/`log_sigma_D = nn.Parameter(zeros(()))` (init `KENDALL_LOGVAR_INIT`), clamped `[-7, 7]`, ndim==0 ⇒ AdamW group (never Muon), EMA-excluded.
  - **`L_C` (curvature on the median)**: `mean of (m[t+1] − 2·m[t] + m[t−1])²` over the patch-major horizon. The training total is `L_KG + CURVATURE_LAMBDA·L_C` — **outside** the fusion, so the trade against `L_D` is that constant and not the moving `log_sigma_D`. `CURVATURE_LAMBDA = 0` leaves the total unchanged. Soft-DTW is warping-invariant, so the shape term buys per-step texture the physiology lacks, most cheaply at the horizon's last steps; this is the term that prices it, against `median_roughness` in `sim_dose_reference.json`. There is no smoothness or seam term.
- **Raw target — no input/target asymmetry.** The target is the raw post-noise `bg_observed` over the horizon, `(B, P, PATCH_SIZE)` mg/dL, NOT f-transformed in the batch, and it is the SAME raw bg the model receives as input.
- **The anchor is read the same way at train and inference.** `data._build_sample` reads it off the raw mg/dL array; `utils.last_bg_mgdl_from_context(context, stats, patch_idx, step_idx)` reconstructs the same physical value from the normalized context by a z-unscale → `kovatchev_f_inv_np` round trip; its default cell is the last step of the last context patch. **Only VISIBLE cells may be indexed**: feat 0 of a masked patch is a legal-looking `z` that decodes to an ordinary mg/dL, so a wrong index yields a plausible anchor rather than an error. `inference._assert_mask_announced` refuses a window whose last context patch is flagged.
- **No carb-noise augmentation.** There is no `CARB_NOISE_AUG_*` and no `data._jitter_carb_norm`; the carb input is the post-noise simulator value, unjittered.
- **Validation runs ONE forward per batch.** The training objective is the forecast, so `val_loss_total`, checkpoint selection and the whole horizon-keyed clinical suite are read off the same forward on the sample as the dataset built it (blind policy included). Past 2 h that forward is scored as two slices (`_VALIDATION_VIEWS`): the first 2 h under the plain names, the whole horizon under `LONG_SUFFIX` (`_8h`) for every pooled figure (`is_paired_key`); per-minute figures appear once, from the shortest slice reaching them (`merge_validation_views`). The table prints pooled rows as `2h / 8h` (`2h / —` for a 2 h model), the arm table once per slice, and selection reads `full_horizon_key('val_loss_total')`. Probes and the clock (`tod_`, `cf_`, `arm_rescue_`) are not split.
- **The tail-arm breakdown rides on that forward and adds none.** `arm_<group>_<metric>` regroups the SAME forecast windows by the arm the horizon came from and by that arm's boundary dose size (18 groups; `ARM_GROUP_COLUMNS`), reporting the headline roughness beside the TRUE target's own in risk space — raw and 3-point-averaged — because the target is noisy CGM and its figure is the model's floor. A window with no cache row carries `NO_TAIL_ARM` and joins nothing. The `arm_rescue_*` reading is separate and DOES spend forwards, one pass per side: it builds the `none` sample of a row beside its dosed twin (`PolyphemusDataset.sample_for_arm`, which shares every other draw so only the boundary dose differs), capped at `VALIDATION_PROBE_N_PATIENTS`.
- **The forecast protocol lives in `metrics/protocols.py`** and nowhere else, scored against **persistence**. It supplies exactly one patch at each of `d = 1..4` per window; `@30/@60/@90/@120` min IS `d = 1..4`. Forecast columns keep the names `metrics.core.suite.compute_suite` defines; `protocols.py` restates none of them.
- **The five proper scoring rules live in `metrics/scoring.py`** and nowhere else: `crps_by_d`, `winkler_by_d`, `coverage_sharpness_by_d` (coverage and the width that bought it, never apart), `joint_coverage_by_d` (simultaneous horizon coverage, distinct from the per-step marginal), and `alarm_operating_curve` (hypo detection rate vs false alarms/day, carrying the **median lead time in minutes** — a detection rate bought at a two-minute lead is not a usable alarm, and neither rate can show that alone). Every rule bins on `d`.
- **Band-edge hypo/hyper detectors.** The headline clinical `hypo_recall`/`hypo_precision` and `hyper_recall`/`hyper_precision` key off the **band edges**, not the median. Derive the edges once: `lo_idx = QUANTILE_LEVELS.index(HYPO_ALARM_QUANTILE_TAU)` (0.25) and `hi_idx = QUANTILE_LEVELS.index(HYPER_ALARM_QUANTILE_TAU)` (0.75) — never a bare literal; then `pred_lo = kovatchev_f_inv(q_tau[..., lo_idx])`, `pred_hi = kovatchev_f_inv(q_tau[..., hi_idx])` (both asserted physical). `pred_hypo = pred_lo < BG_HYPO_THRESHOLD`, `pred_hyper = pred_hi > BG_HYPER_THRESHOLD` — the clinically conservative call on each side. `true_hypo`/`true_hyper` stay off the TRUE bg. **Recall is strict** (`TP/#true`). **Precision forgives near-boundary false alarms** within `EXCURSION_PRECISION_TOLERANCE_MGDL`, so CGM noise near a threshold doesn't deflate it; precision rows carry a `±k` suffix, recall rows don't.
- **Diagnostics that are not selection metrics.** `sign_balance@{30,60,90,120}` (fraction of true BG strictly below the median, target 0.5 — a directional-bias / mean-collapse witness); `inner50_cov@{30,60,90,120}` (empirical coverage of `[τ.25, τ.75]`, target 0.5); the central-90% marginal per-`(h,τ)` coverage; `median_roughness` / `median_roughness_far`; the excursion-amplitude block `exc_*`; the counterfactual `cf_*` rows; the in-training conformal probe `conf_*`. All uncoloured, none feeds the loss or selection.
- **Counterfactual probe.** `train._run_counterfactual_probe` runs eight arms on one shared context per window: baseline, carb and insulin at `_CF_LADDER` (½/1/2×) multiples of `CF_CARB_BOLUS_G` / `CF_INSULIN_BOLUS_U` with each rung its own dose-scaled curve, and the carb dose with the bolus the sample's `icr` prescribes. Every figure is a DIFFERENCE from the baseline at the TERMINAL step (never a horizon extremum: a rising window's minimum sits at step 0, where no dose has acted). `cf_*_sign`, `cf_*_monotonic`, `cf_*_onset_frac` are fractions; `cf_*_gain` is the median of the model's terminal Δ over the dose's logged curve mass inside the horizon — mg/dL per gram, × ICR for insulin; the UVA/Padova simulator has no closed-form open loop to divide by — `cf_*_linearity` the 2×/1× ratio (`cf_insulin_linearity_ref` from the PK), `cf_*_onset_lag_min` the minutes from the dose to ±`_CF_ONSET_MGDL`, `cf_insulin_preaction_dbg` the mean Δ inside the first 15 min (a bolus expected to bring a meal reads positive), `cf_meal_coverage` `1 − Δ_meal+bolus / Δ_carb`. **The probe reports NO rescue share**: its baseline is the model's own undosed forecast, so the denominator would be the windows the MODEL predicts go low, not the windows that do.
- **`sim_dose_reference.py` owns the probe's dose definitions AND the table's every `ref`.** `_CF_LADDER`, `_CF_ONSET_MGDL`, `_CF_PRE_ACTION_STEPS`, `_CF_LINEARITY_FLOOR_MGDL`, `_cf_bolus_curve`, `_cf_onset_step`, `_cf_median` live there and train.py imports them, so probe and reference cannot drift. It measures the simulator's own answer by `copy.deepcopy`ing the simulator at 240 `cache_simulator.simulate_to_boundary` boundaries, `behaviour_enabled = False`, one injected arm against an undosed twin with identical noise, and divides the 120-minute difference by the same curve mass the probe uses. Output is `sim_dose_reference.json` beside `normalization_stats.json`: per figure a median (a mean for `cf_insulin_preaction_dbg`, matching the probe) with p10–p90 and n, stamped with the polyphemus-sim commit. The table reads its `ref` from there and renders **`ref unknown`** when the file is absent — never a literal. The same file carries `median_roughness` / `median_roughness_far` of the **noise-free expected tail** (the four arms re-run with `sim.rng` wrapped so every `normal` draw returns its own mean; `bg_observed`, since that is what the model predicts), and those are the two roughness rows' targets. **Regenerate after ANY polyphemus-sim change**: `python sim_dose_reference.py --rows 240 --workers 8`.
- **One rescue metric per side, and it names its reference.** `train._run_paired_rescue_probe` builds a row's `none` sample beside its dosed twin — `carbs` for the low side, `bolus` for the high (`ARM_RESCUE_SIDES`) — sharing context, width and mask, so only the boundary dose differs. Of the rows whose `none` tail crosses the threshold past `ARM_RESCUE_LAG_STEPS`, it reports the share whose dosed tail does not, once off the truth and once off the model. Columns are `arm_rescue_{low,high}_{true,model}_{share,n}`; both lines print under the tail-arm box. Cache-only: an on-the-fly row re-simulates twice for no new arm.
- **Time-of-day probe (co-trains the trunk; PER-PATCH categorical).** A 2-layer SiLU MLP over EVERY horizon patch's hidden state (no mean-pool) emits `time_pred (B, P, TIME_PROBE_N_BINS)` circular hour-of-day logits, so every horizon representation the BG head also reads is forced to encode the absolute clock. It is **built under a saved/restored RNG state and re-inited LAST in `_init_weights`**, so every forecast-weight RNG draw is byte-identical with or without it (regression-tested by `test_probe_construction_preserves_forecast_init_rng`). With `TIME_PROBE_DETACH = False` its loss co-trains the shared trunk; the forward VALUE of `q_tau`/`median` is unchanged either way, since the head never feeds them. `TIME_PROBE_N_BINS = round(24 / PREDICTION_HORIZON_HOURS)` and `TIME_PROBE_BIN_HOURS` tiles 24 h exactly. **Row `p`'s hour target is `bg_formula_data['slot_hour'][:, p]`, the true hour of horizon patch `p`.** Loss = per-patch CE against a wrapped-Gaussian circular soft label (`utils.time_of_day_bin_ce`, `TIME_PROBE_LABEL_SMOOTH_BINS`; `<=0` ⇒ one-hot), plus a separate teacher-forced **cross-window** penalty (`TIME_PROBE_CROSS_WINDOW_WEIGHT`) coupling consecutive INDEPENDENT-forward windows: `data.py` ships `batch['next_window']`, train.py runs a 2nd forward on it, and `utils.time_cross_window_consistency_loss` rotates window k's origin resultant by `2π·PREDICTION_HORIZON_HOURS/24` and matches window k+1's in the raw `(cos, sin)` plane (atan2-free). Both terms are scaled by `TIME_PROBE_LOSS_WEIGHT` in the TRAINING backward ONLY — never in `risk_total_loss`, `val_loss_total` or checkpoint selection. **Decode** via `utils.time_of_day_decode_bins(logits, n_bins) -> (hour, R)`: softmax, probability-weighted resultant, `hour = atan2(sin, cos)`, `R = hypot(cos, sin) ∈ [0,1]` as the confidence. Reported: `tod_mae_h` / `tod_acc_*` / `tod_conf`, the clock-reliability rows `tod_bias_h` / `tod_std_h` / `tod_p90_h` / `tod_gross_rate` / `tod_mae_hiconf`, and the jump witnesses `tod_jump_h` and `tod_xwin_jump_h`. These need the full residual distribution, so `_run_validation` accumulates per-sample arrays and finalizes once; circular stats via `utils.circular_bias_hours` / `circular_std_hours` (naive angle averaging breaks at the 24 h wrap). **Clock-face surfaces** are diagnostic-only: `inference.predict` / `predict_what_if` / `predict_rolling` take a trailing opt-in `return_time=False` whose default adds no key. The geometry lives in ONE tested numpy place — `utils.aggregate_origin_belief` and `utils.clock_wedge_geometry` — consumed by two thin no-math adapters, `gui_renderer.draw_clock_face` (pygame) and `clock_face.draw_clock_axis` (matplotlib).
- **Checkpoint selection (single "best" snapshot).** `polyphemus_best.pt` is saved on the minimum `val_loss_total` (= `risk_total_loss` on the validation forward); the periodic `polyphemus_step_{N}.pt` snapshots are independent. Loaders also accept the pre-rename `t1dmai_*.pt` names (`utils.best_checkpoint`), since older runs on disk carry them. There is no clinical-composite selector. The checkpoint carries `arch_version` (`risk-v7`) and `loss_schema` as provenance; `exporters.modified_forward.load_model` refuses any other `arch_version`.
- **CSV/log keys.** `training_log.csv` carries `loss_total`, `loss_Q`, `loss_D` (with `loss_D_shape` / `loss_D_tdi`), `loss_M`, `loss_C`, the two Kendall-Gal weights `log_sigma_Q` / `log_sigma_D`, and `step_w_drift` / `step_w_rowsum_dev`, at `LOG_INTERVAL` cadence with an EMA-smoothed total. `validation_log.csv` carries the forecast columns, the diagnostics above and the `cf_*` / `conf_*` blocks. Update the header AND the row writer together.
- **Conformal-calibration partition — ACTIVE.** A third `PolyphemusDataset` on a disjoint seed band (`master_seed + CALIBRATION_RESERVE_SEED_OFFSET`, disjoint from the train hashed seeds and from normalization's own offset band) feeds split-conformal recalibration of the BG bands. It touches neither the loss nor the headline validation metrics.
- **Conformal layer (`conformal.py`, pure numpy, mg/dL).** `fit_quantile_conformal(cal_q (N,S,K), cal_true (N,S), levels, median_idx) -> delta (S,K)` — per-(step, quantile) ASYMMETRIC split-conformal: `delta[s,k]` is the side-aware empirical τ-quantile of the residual `true − q_k` (`_conformal_offset`: `ceil((n+1)τ)` for an UPPER edge τ≥0.5, `floor((n+1)τ)` for a LOWER edge τ<0.5 — `ceil` on a lower edge is anti-conservative). `apply_quantile_conformal` adds `delta` and re-enforces the three LOAD-BEARING invariants (unit-tested): MEDIAN held FIXED, fan kept MONOTONE, all-zero delta = identity. The delta is mg/dL (downstream of `f_inv`) and must be RE-FIT per target distribution — validity rests on cal/test exchangeability.
- **Mondrian (region-binned) conformal — `mondrian.py`.** `conformal.py` fits one MARGINAL delta, which under-covers one regime and over-covers the other. `mondrian.fit_mondrian` re-fits it once per REGION bin, where the bin is a function of the WINDOW taken from where the forecast is HEADING (`forecast_destination` — the median line's mean over the final patch), not from the last observed BG. `REGION_EDGES = (110.0,)`: one edge inside the euglycaemic band. **A bin edge at a clinical threshold (70) is the one placement to avoid** — it splits the windows that decide the alarm across two separately-fit corrections and starves the low bin. Because the median is held fixed, a window's region is identical before and after correction, so the binning is not circular. **Below `n = 39` a bin takes the MARGINAL delta** and `fit_mondrian` records that it did: at τ=0.05 the order statistic `floor((n+1)τ)` only reaches index 2 at `n >= 39`, so below that the bin's own offset IS its most extreme residual. Every coverage figure is reported with `n`, the DISTINCT PATIENT count and the MEAN BAND WIDTH — coverage alone is not interpretable, since it is bought with width.
- **`calibrate_conformal.py` fits the forecast band.** The delta is written to `ckpt['conformal_delta']` — that is the band that ships. **`inference.predict` and `predict_rolling` never load it themselves**: each takes a `conformal_delta` argument defaulting to `None` (⇒ raw bands, bit-identical) and applies it only when the caller passes it. `metrics/core/report.py.load_model` is what lifts it off the checkpoint, onto `m.conformal_delta`, for its call sites to forward — and some paths pass `None` deliberately, so a band's calibration state is a property of the call, not of the checkpoint.
- **Disjoint cache slabs — no train/val leak.** `data.py` partitions the cache index space into DISJOINT train/val/cal slabs via a `cache_partition` argument, so the val and cal seed bands cannot collapse back onto train rows through `patient_seed % pool_size`. The validation datasets train.py builds pass `cache_partition='val'`.
- **The horizon IS a counterfactual tail (`SPEC/cache.md`).** A row is `context_steps` of behaviour-on context ending at a boundary, plus four behaviour-off `tail_` arms of `tail_steps` — `none`, `bolus`, `carbs`, `bolus_carbs`, in that frozen order, the index being the arm's identity. `__getitem__` draws one arm uniformly off its own substream, `row_trajectory` concatenates the context and that arm's tail per channel — read as its first `PREDICTION_PATCHES·PATCH_SIZE` steps, so a cache tail longer than the horizon serves it and a shorter one is refused — and `_build_sample(boundary=True)` crops `n_ctx ∈ [MIN, MAX]` patches from the RIGHT end. The arm index and its two boundary doses (`tail_dose_bolus_u`, `tail_dose_carb_g`, present only under `--events`) ride in `bg_formula_data`; `MAX_BOLUS_ONLY_U` / `--max-bolus-only-u` redraws a TRAINING `bolus` draw over the other three arms above that dose, off its own substream entered only when it fires, and the `val`/`cal` slabs refuse it so both runs score one window set. So the horizon's doses and its BG come from the same arm by construction — there is no second place to keep them in step. `data.py` validates `cache_format`, `context_steps`, `tail_steps`, `tail_arms` and `tail_channels` at construction; it holds no simulated-hours scalar to compare against.
- **The cross-window time probe shifts BACKWARD on a boundary row.** Nothing exists past the tail, so `_build_sample` pairs window k with the window one horizon EARLIER whenever `n_ctx + 2·PREDICTION_PATCHES` overruns the row. `circular_hour_residual` is signed, so a negative advance is a legal coupling; at `n_ctx = MAX_CONTEXT_PATCHES` there is no room either way and the placeholder branch (`valid=False`) takes over.
- **Rolling prediction BG fill.** `predict_rolling()` is **BG-autoregressive only**: `median → f_inv → mg/dL → normalize → bg_absolute slot 0`. carb (feat 1) / insulin (feat 2) come from `overrides_fn` if supplied, else from the **zero-RAW normalized baseline** — `normalize(0.0)` per channel, NOT `torch.zeros`, whose `z = 0` is a phantom event that corrupts a no-dose roll. The caller MUST pass `normalization_stats`: `predict_rolling` raises `ValueError` on `None` rather than falling back to the CWD file.
  - **A sparse channel's `z = 0` decodes to `expm1(mean)`, NOT to `mean`.** `z = 0` is the channel's own fitted log1p-space mean, and the sparse inverse is `expm1(z·std + mean)`. Compute the phantom, never read it off `normalization_stats.json`, whose `mean` field is the log1p-space mean rather than its image. The gap is pool-dependent; the `expm1(mean)` relation is not.
  - **The rolling band carry is `predict_rolling`'s own, not `assemble_quantiles`'s.** Each roll measures its NATIVE terminal-step offsets — SIX of them, one per level, `q_tau[-1,-1,med+1+k] − m` and `m − q_tau[-1,-1,med-1-k]` — on the PRE-carry fan; re-opens that roll's fan to `hypot(carry_k, native_offset_k)` per level about the untouched median; derives `bands = f_inv(q_tau)` from the widened fan, with conformal on top of that; and only THEN folds the native offsets into the carry, also in quadrature. So roll 0 is unwidened and each level's carry grows like `√n` over `n` rolls. Two ways to get this wrong, both of which have been in the tree: ONE carry shared by the levels re-seeds every level from the outermost one's accumulation, so the next roll's .75 edge opens outside this roll's .95 edge and the fan flattens into a slab; and ADDING the carry rather than composing it in quadrature is the perfectly-correlated bound, twice too wide by the fourth roll and pinned to the physiological rails by the eighth. Note that `hypot(carry_k, native_k)` IS the terminal offset of the fan just drawn, which is what `polyphemus-common/SPEC/inference.md` §9 tells a consumer to read — reading it off the post-carry fan is correct, and `Polyphemus`'s `RollingForecaster.terminalOffsets` does exactly that. What would double-count is reading it off the post-carry fan and then folding it into the carry AGAIN.
- **No validation metric outlasts one forward.** A sample ends at its boundary plus a `PREDICTION_HORIZON_HOURS` prefix of the tail (`SPEC/cache.md`), so there is no truth past it to score. `BG_HORIZONS_MIN` (30/60/120/240/480) and `COVERAGE_HORIZONS_MIN` (30/60/90/120/240/480) in `train.py`, cut to the trained horizon, and the whole `night_bg_*` block is the nocturnal subset of that SAME single forward — not a second, rolled family. There is no rolling pass in validation and no `roll_n` / `roll_skipped` / `roll_ctx_patches` column. `predict_rolling` stays: it is the app contract (`inference.py`, `polyphemus-common/SPEC/inference.md` §9) and the GUI's `F` key, and `metrics/` rolls to `metrics.core.horizons.FIGURE_HORIZON_HOURS` for its offline figures on live-simulated patients, whose truth does outlast a forward. Do not reintroduce a validation-side roll for a `NIGHT_LONG_HORIZON_*` constant; none exists.

## The export

`exporters/modified_forward.py` runs the forecast. Its inputs are `patches` and the struct mask,
nothing else. It differs from `Polyphemus.forward` in exactly two ways, both required by the on-device
contract (`polyphemus-common/SPEC/inference.md`):

1. its mask input is an external **additive float** struct mask, `NEG_FILL = -30000.0` where
   blocked (not `-inf`, so an fp16 NPU softmax stays finite; in fp32 `exp(-30000)` underflows to 0.0,
   making it bit-identical to `-inf`), built from the training-time
   `utils.create_attention_mask_from_visible` at a fixed `T`, with the horizon and any flagged
   context gap masked;
2. the graph is **cut at `head_raw`** `(B, P, S, 1 + 2·N_SPREADS)` in risk space — no `anchor_bg`, no
   `assemble_quantiles`. Everything downstream is the consumer's.

It emits three outputs in a fixed order: `head_raw`, `time_logits`, and `hidden` — the
final-normed hidden state of EVERY patch. `exporters/head_weights.py` writes `bg_head` and `step_weight` beside the
artifact as a flat fp32 file with a sha256, so a consumer takes the last `P + 1` rows of `hidden`
as the nodes, applies `step_weight` and reproduces `head_raw`, with an adapter free to act on the node states
ahead of the step map; the export checks that reproduction on every run.

`--seq-len` exports a shorter window as a cheaper artifact with a shorter memory, and the descriptor
reports the context THAT artifact accepts. `exporters/descriptor.py` is the SOLE pre/post source for
the on-device core: the app reads the artifact plus the descriptor and never parses the `.pt`. Three
engine modules sit on the same modified forward — `executorch_xnnpack.py` (fp32 CPU, the
reference/authority), `executorch_vulkan.py` and `litert_npu.py` — each self-checking on host that
the modified forward matches the stock bool-mask forward's `head_raw`, for a plain forecast AND
for a window with a CGM gap patch in its context, and that the lowered artifact matches
eager. `exporters/rust_golden.py` emits the fixture the consumer's own reimplementation is pinned
against.

## Code style

- All tunable params as module-level UPPERCASE constants in `config.py`. Never duplicate them.
- Type hints on all function signatures. Docstrings with tensor shapes on all public functions.
- Assertions at function boundaries for shape validation.
- No comments unless asked.

## Documentation sync

Code changes that alter architecture, training, data pipeline, or user-facing interfaces must also update the corresponding markdown in the same change:

- `ARCHITECTURE.md` — model/loss/training specification
- `README.md` — benchmark results only: built from `results/` and `screenshots/` by `leaderboard.py`
- `docs/USAGE.md` — public summary: model, training, tools, export
- `docs/INFERENCE.md` — a **stub**: the model contract is specified once for the whole suite in `polyphemus-common/SPEC/inference.md`. Never restore a copy of it here; keep only what is local to this repository.

Markdown drift is a bug. Prefer editing sections over appending. Delete stale paragraphs rather than leaving them. `README.md`, `ARCHITECTURE.md`, `docs/` and `docs/COMPARISON.md` are PUBLIC — no second person, no prescriptive prose, no ranked action items, no speculation about future work.

## Key files

- `config.py` — all hyperparameters as uppercase constants (single source of truth)
- `model.py` — Polyphemus model class; `build_rope_cache`, `apply_rope`, `attention_weights` (the softmax SDPA forms internally and never returns, tapped by `TemporalSelfAttention.attn_sink`)
- `data.py` — on-the-fly and cached sample generation; `mask_horizon`, `anchor_step`, `sample_gap_patches` / `scenario_gap_patches` / `mask_context_gaps`, `_pad_and_mask`, `BG_MASKED_FEAT`, `zero_dose_fill` / `blind_masked_doses`, and `stored_masked_channel_policy` / `checkpoint_masked_channel_policy` — the SINGLE reader of the stamp's absent-key convention, which every consumer goes through
- `train.py` — training loop entry point
- `validate.py <checkpoint>` — `train.py`'s `_run_validation` and table, standalone, at the checkpoint's dims (`finetune._apply_checkpoint_dims`), policy (passed as `blind`) and stored normalization stats; without `--backup` the `val` patients `train.py` draws for that master seed, live or from `--cache-path`; with `--backup` the gap-free runs of the trailing `polyphemus_converter.TEST_DAYS`; `--gap` injects one `data.GAP_SCENARIOS` span into every window. `overfit_ratio` is simulator-only
- `inference.py` — prediction functions (standard, what-if, rolling), each with an opt-in `return_time`, and `predict_rolling` with an opt-in `return_rolls` (per-roll `context` / `overrides` / sliding-window `offset`, so an attribution pass re-runs ONE roll instead of restating the slide); every one forecasts the trailing `PREDICTION_PATCHES`, and a context patch flagged `bg_masked` passes through as a CGM gap
- `normalization.py` — channel statistics; `CHANNEL_NAMES`, `SPARSE_LOG1P_CHANNELS`, `RISK_SPACE_CHANNELS`, `load_normalization_stats` (validating)
- `muon.py` — Muon optimizer implementation
- `utils.py` — seed hashing, the two attention-mask builders, `kovatchev_f` / `kovatchev_f_target` / `kovatchev_f_inv` (+ numpy siblings, the only b↔c bridges), `assemble_quantiles`, `bspline_step_weights` / `forecast_step_weights` / `step_states`, `last_bg_mgdl_from_context`, the clock-face core (`aggregate_origin_belief`, `clock_wedge_geometry`), `ModelEMA`
- `risk_loss.py` — `risk_total_loss` (pinball + DILATE over the horizon mixed with MSE by `MSE_ALPHA` + Kendall-Gal combine + `CURVATURE_LAMBDA·L_C` outside it; f-target applied once)
- `dilate.py` — vectorized batched soft-DTW (`SoftDTWBatch`); TDI is its directional derivative via a finite difference
- `cg_ega.py` — vectorized CG-EGA (Kovatchev 2004) clinical-accuracy metric
- `dts_grid.py` — the DTS Error Grid (Klonoff 2024): the closed-form risk function, its five zones, and the 50 mg/dL clamp that is a reading of the paper's prose rather than of its formula; reported beside Clarke and never as A+B
- `conformal.py` — marginal split-conformal recalibration (`fit_quantile_conformal` / `apply_quantile_conformal` / `band_coverage`); median-fixed, monotone, zero-delta identity
- `mondrian.py` — region-binned conformal: `forecast_destination`, `region_bin`, `fit_mondrian`, `apply_mondrian`, `bin_report`
- `calibrate_conformal.py` — post-training fit of the shipped forecast `conformal_delta` on the reserved partition
- `metrics/scoring.py` — CRPS, Winkler, coverage-with-sharpness, joint horizon coverage, alarm operating curve with median lead; all binned on `d`, all mg/dL at the boundary
- `metrics/protocols.py` — the fixed forecast protocol (vs persistence), the `d` axis, column naming and the cohort census
- `exporters/` — `modified_forward.py` (the modified forward + struct mask + checkpoint load), `head_weights.py` (the head side file, the adapter seam), `descriptor.py` (the on-device JSON contract), `rust_golden.py` (the consumer's pipeline fixture), and the `executorch_xnnpack` / `executorch_vulkan` / `litert_npu` engine modules
- `deploy_model.sh <checkpoint> [model-id]` — XNNPACK export under `.venv-export` into `exported/<id>/`, then `adb push` of the `.pte`, head file and descriptor into Polyphemus's external-files `models/`; the id defaults to the capacity directory of a checkpoint under `models/<capacity>/checkpoints/` and is required for any other path, since a repeat push overwrites; the app discovers it on its next service start
- `attribution.py` — the read-only diagnostic behind the GUI's strips: `capture_attention` arms `model.TemporalSelfAttention.attn_sink`, `rollout` composes the layers, `channel_saliency` folds the signed `grad ⊙ input` back onto `CHANNEL_NAMES` over the step-major stride, and `explain` runs both off ONE `inference._run_forward(grad=True)`, for the whole horizon or a sub-span of it. Attention has no channel axis — `patch_embed` mixes the features into one token — so "which channel" is the gradient's answer, never the attention map's
- `model_health.py` — capacity audit of a checkpoint, keyed to `resize_model.py`'s knobs plus the context window; weight evidence always (optimizer staleness replayed over `_build_optimizers`' two Muon groups, drift, spectra, per-(layer, head) and per-(layer, unit) strength), and under `--data N` activations, per-head attention entropy / self-mass / lag reach, block influence and CKA, the spline's per-step departure, one-at-a-time ablation of every head / sublayer / block, a context-truncation ladder and keep-top-k width ladders, all scored by Δ pinball on the same windows; the data pass re-imports `model` and `data` against the checkpoint's dims, builds its windows on the `val` partition under the CHECKPOINT's `masked_channel_policy`, and the verdicts defer to the ladders where they exist
- `resize_model.py` — rewrites `config.py` from manual architecture overrides; reports the resulting parameter count (computed, not targeted)
- `polyphemus_sim/cache_simulator.py` (external, in the polyphemus-sim repo) — pre-generates a compressed simulator pool consumed by `PolyphemusDataset(cache_path=...)`, and emits the three-channel `normalization_stats.json` alongside `meta.json`. It also owns the on-the-fly path: `data.simulate_row` calls its `simulate_row`, so a simulated row and a cached row come off one builder
- `metrics/core/` — the shared evaluation core: `schema.py` (the canonical `Segment`), `features.py` (the model-input bridge), `calibrate.py` (window collection), `horizons.py`, `suite.py` (the metric definitions), `run_eval.py` (the driver) and `report.py` (README/JSON/figure assembly). `report.load_model` builds `Polyphemus()` and loads the state dict, attaching `conformal_delta` without changing its return tuple
- `metrics/sim/` — the one evaluation report: announced-event forecasts on fresh polyphemus-sim patients at fixed seeds
- `metrics/` (top level) — `day_curves.py` (the shared 48 h figure machinery) with `curves_sim.py` as its driver, writing its panels to `metrics/sim/figures/` and no JSON; `whatif.py` (the dose-response probe), writing `metrics/whatif.json` and its panels to `metrics/figures/`; and `attention.py` (the attention-geometry probe: offset profile, side split and channel shares per `d`, writing `metrics/attention.json`). `attention.py` reports TWO attention series per cell — the Abnar & Zuidema rollout and the raw final layer — because the rollout's `0.5·A + 0.5·I` residual term puts `0.5**N_LAYERS` of the mass on the query by construction, which makes its self-mass figures incomparable across capacities; compare capacities on `final_layer`. The shared chrome — palette, source→hue map, mark and label conventions — lives in `metrics/figstyle.py`, the single copy: never inline a colour or an rcParam in a probe. `metrics/rebuild_all.sh` runs all of them.
- `make_card.py`, `make_figures.py`, `make_readme_figures.py` — model-card, training-figure and README-figure generation
- `gui.py`, `gui_renderer.py`, `gui_controls.py`, `gui_state.py`, `clock_face.py` — the pygame GUI and the two clock-face host adapters. It forecasts the trailing horizon, rolls it (`F`), and paints what-if doses; there is no free-form masking
- `models/<capacity>/` — the trained-model tree: `checkpoints/`, `logs/`, `figures/`, `metrics_sim/`, one directory per capacity. the root `compare.py` reads that tree and writes `comparison/`
- `tests/` — pytest suite

## Testing

- Run `python -m pytest tests/ -v -s` after every implementation phase.
- The `-s` flag is critical — tests print diagnostic `[DUMP]` lines that catch silent numerical issues.
- Test with `num_workers=0` to avoid multiprocessing issues during debugging.
- Verify the attention mask visually before trusting it.
- Check for NaN after every new component is added.
- `test_no_mask_conditioning.py`, `test_scoring.py` and `test_mondrian.py` are the gates on the forecast objective; `tests/test_bitident.py` pins the forward against `tests/bitident_ref.json`.

## Simulator

- Located at `./polyphemus_sim/` (a symlink to the sibling checkout, read-only). Import: `from polyphemus_sim.simulator import T1DMSimulator`.
- Simulator values are in "amount per step" units (grams/step for carbs, units/step for insulin).
- The model works in normalized space. Track which representation you are in at every point.

## Running tests

Do **not** wrap pytest (or any test command) in `timeout`. Some tests in this
repo run long simulator warmups or training-step smoke checks and a hard
timeout will mask real convergence/throughput regressions as spurious failures.
If a test appears to hang, investigate the test itself rather than killing it
with `timeout`.

Use the Bash tool's own `timeout` parameter (in milliseconds) only when you
genuinely need a wall-clock limit on a long-running command, never to
short-circuit a test.

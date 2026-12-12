# HOWTO

Operating procedure for a pretraining job: capacity, context window,
normalization statistics, run. `docs/USAGE.md` describes the model.

---

## The short version

```bash
cd ~/Desktop/polyphemus-ai

# 1. capacity — writes config.py
venv/bin/python resize_model.py --d-model 128 --heads 8 --layers 8

# 2. statistics must match the pool
cp ~/Desktop/polyphemus-sim/cache_balanced_cf/normalization_stats.json normalization_stats.json

# 3. gate: fails on any mismatch
venv/bin/python scratch/preflight.py ~/Desktop/polyphemus-sim/cache_balanced_cf

# 4. run
venv/bin/python train.py --cache-path ~/Desktop/polyphemus-sim/cache_balanced_cf
```

Always `venv/bin/python`. A bare `python` lacks `blosc2` (it fails only on
reaching the cache) and runs a different torch than the venv pins. The exporters
run under `.venv-export` (§5); the zoo's Chronos-2, TimesFM 2.5 and Timestral
under `.venv-zoo` (`requirements-zoo.txt`).

---

## 1. Capacity

`resize_model.py` rewrites `config.py`. There is no CLI flag, because every
module reads its dimensions from `config` at import.

| rung | command | parameters |
| --- | --- | ---: |
| nano | `--d-model 32 --heads 2 --layers 2` | 37,779 |
| small | `--d-model 64 --heads 4 --layers 4` | 278,547 |
| medium | `--d-model 128 --heads 8 --layers 8` | 2,155,539 |

`FFN_DIM`, `BG_HEAD_HIDDEN` and `TIME_PROBE_HIDDEN` are multiples of `D_MODEL`.
`HEAD_DIM = D_MODEL // N_HEADS` is 16 at all three rungs. The model carries no
buffers.

`--report-only` prints the projection and writes nothing:

```bash
venv/bin/python resize_model.py --d-model 32 --heads 2 --layers 2 --report-only
```

---

## 2. Context window

A patch is 30 minutes.

| window | `--max-context-patches` | `MAX_SEQ_LEN` |
| --- | ---: | ---: |
| 24 h | 48 | 52 |
| 48 h | 96 | 100 |
| 72 h | 144 | 148 |

Every window ends in the same horizon: its last `PREDICTION_PATCHES` patches,
one at each of `d = 1..4`.

```bash
venv/bin/python resize_model.py --min-context-patches 48 --max-context-patches 96
```

- **Set `--min-context-patches` too.** Training draws `n_ctx` uniformly from
  `[MIN, MAX]`; every evaluation entry point scores at `MAX_CONTEXT_PATCHES`.
  Raising only the ceiling leaves the mean training context far below the
  scored width. The live pair is 168 / 336 patches.
- **48, 96 and 144 are the clean widths.** Hour-of-day coverage is exactly
  uniform when `n_candidates % 48 == 0`, where
  `n_candidates = N/PATCH_SIZE − PREDICTION_PATCHES − n_ctx + 1`. This holds for
  a window cropped anywhere from a trajectory. A cache row has a fixed boundary
  and a warm-up offset drawn uniformly over the day, so its hour-of-day coverage
  comes from the pool, not the width.
- **Evaluation sets shrink with the window.** `metrics/core/calibrate.py` drops
  segments shorter than context plus horizon, and segments are cut at every CGM
  gap over 30 minutes. Two context widths are scored on two different window
  sets.
- **Attention cost is quadratic in `MAX_SEQ_LEN`:** 100 costs about 3.7× the
  attention memory of 52; 148 about 8.1×.

---

## 3. Pool and statistics

Two pools, both 10⁶ rows. Neither loads: they predate the counterfactual tails,
and `data.py` refuses a cache whose `cache_format` is not `blosc2-ndarray-v5` or
whose `tail_steps` is not the forecast horizon. Rebuild with the current
`polyphemus-sim/cache_simulator.py`; its defaults are the contract geometry.

| pool | `hypo_oversample` | steps below 70 mg/dL |
| --- | ---: | ---: |
| `cache_balanced_cf` | 0.0 | 5.90% |
| `cache_hypo_cf` | 0.5 | 11.29% |

`normalization_stats.json` in the repository root is **per pool**, and
`train.py` loads it regardless of `--cache-path`. A mismatch raises nothing: the
run trains in a z-space that does not describe its data. `|z_bal − z_hypo|`
reaches 0.767 at `f(10)`, in the hypoglycaemic range.

Switching pools switches both:

```bash
cp ~/Desktop/polyphemus-sim/cache_hypo_cf/normalization_stats.json normalization_stats.json
venv/bin/python scratch/preflight.py ~/Desktop/polyphemus-sim/cache_hypo_cf
```

### What preflight checks

`scratch/preflight.py <cache>` exits 0 when a run is safe to start. Each check
covers a fault that otherwise yields a complete, plausible validation table:

| check | what is otherwise silent |
| --- | --- |
| statistics match this pool | no code path opens `<cache>/normalization_stats.json`; the CWD file wins |
| pool identity | `data.py` compares the geometry keys, warmup, `dt_minutes`, channels and format — not `hypo_oversample` or `hypo_min_frac`, the only fields that distinguish the two pools |
| pool is complete | the `.partial` staging files are full-size from the first byte, so a half-built cache looks finished by size alone |
| statistics well-formed | one entry per channel, each `std > 0`; a zero std divides by `0 + 1e-8` and scales that channel by about 1e8 |

It is advisory; nothing calls it automatically.

---

## 4. Running

```bash
venv/bin/python train.py --cache-path ~/Desktop/polyphemus-sim/cache_balanced_cf
```

CLI overrides `config.py`; the run prints the resolved configuration and each
value's source before starting:

```bash
venv/bin/python train.py \
    --cache-path ~/Desktop/polyphemus-sim/cache_balanced_cf \
    --total-steps 5000 \
    --batch-size 128 \
    --validation-interval 500 \
    --log-interval 25 \
    --warmup-steps 200
```

`--batch-size` defaults to 512. On an 8 GB card, 128 is the starting point.

**`--run-dir` isolates a run.** `checkpoints/` and `logs/` are created inside it.
Without it, runs share the repository root and interleave their CSVs; the damage
shows as a short file, not an error.

```bash
venv/bin/python train.py \
    --cache-path ~/Desktop/polyphemus-sim/cache_balanced_cf \
    --run-dir runs/baseline
```

`--max-bolus-only-u U` caps the training draw: a sample that draws the
bolus-only arm from a row whose intended boundary bolus exceeds `U` redraws
uniformly over the other three arms. `bolus_carbs` is untouched; the validation
and calibration slabs refuse the setting. The value is stored in the
checkpoint's `training_config` and in `<run-dir>/logs/resolved_config.json`. It
needs a cache built with `cache_simulator.py --events`, which stores the per-row
boundary doses.

### Output

| path | contents |
| --- | --- |
| `<run-dir>/checkpoints/polyphemus_best.pt` | lowest `val_loss_total` so far |
| `<run-dir>/checkpoints/polyphemus_step_N.pt` | periodic and final |
| `<run-dir>/logs/training_log.csv` | per-step losses |
| `<run-dir>/logs/validation_log.csv` | one row per validation |

Selection is on `val_loss_total`, from the full-window forward.

The validation table prints every `--validation-interval` steps.
`@30/@60/@90/@120` minutes are `d = 1/2/3/4`, the distance in patches to the
nearest visible evidence. A parenthesised count such as `(76st)` is the row's
event count; some bins are small.

On a cache run a second box follows: forecast figures by tail arm and by
boundary-dose size, the truth's roughness beside the model's, and two paired
rescue lines — `none` vs `carbs` below 70 mg/dL, `none` vs `bolus` above 180 —
each with the truth's share, the model's, and an n for both. These are the run's
only rescue figures. CSV columns: `arm_<group>_<metric>` and
`arm_rescue_<side>_<tag>_<stat>`.

Every `ref` on a counterfactual row, and the target on both `median_roughness`
rows, comes from `sim_dose_reference.json`: the simulator's measured dose
response and noise-free tail roughness. It is regenerated from the polyphemus-ai
checkout after any polyphemus-sim change, and committed; while it is missing the
table prints `ref unknown`.

```bash
venv/bin/python sim_dose_reference.py --rows 240 --workers 8
```

The table is a summary. `logs/validation_log.csv` carries every metric on every
row, including families the table omits.

### Checking a finished run

```bash
venv/bin/python scratch/smoke_report.py
```

Reports whether every logged loss stayed finite, `loss_ema` fell, the per-`d`
columns are populated, and a best checkpoint was written. A missing checkpoint
signals a NaN reaching validation: `nan < best` is False against the initial
infinity.

---

## 5. Release

The export ships raw bands. The descriptor's `conformal` block is disabled;
polyphemus-android fits its own correction per patient
([polyphemus-common/SPEC/inference.md](https://github.com/0xdeadf1sh/polyphemus-common/blob/main/SPEC/inference.md) §8.4).
`calibrate_conformal.py` writes `conformal_delta` into the checkpoint for
host-side inference; `inference.predict` applies it when given one:

```bash
venv/bin/python calibrate_conformal.py --checkpoint checkpoints/polyphemus_best.pt
```

A delta is tied to the weights and partition it was fitted on; on other weights
it gives a finite, plausible, wrong band. `--no-write` reports the fit without
writing the checkpoint.

The exporters need `executorch`, whose `torch>=2.12` and CPython 3.10–3.13
bounds conflict with the training environment, so they run under
`.venv-export`, pinned by `requirements-export.txt`:

```bash
python3.11 -m venv .venv-export
.venv-export/bin/pip install -r requirements-export.txt
```

`deploy_model.sh` exports and pushes to an attached phone. The model id defaults
to the capacity directory of a checkpoint under `models/`; elsewhere, pass it
explicitly:

```bash
.venv-export/bin/python -m exporters.executorch_xnnpack \
    --checkpoint checkpoints/polyphemus_best.pt \
    --out-dir exported

./deploy_model.sh checkpoints/polyphemus_best.pt d16_dilate
```

---

## Worked example: nano at 48 h on the balanced pool

```bash
cd ~/Desktop/polyphemus-ai

venv/bin/python resize_model.py \
    --d-model 32 --heads 2 --layers 2 \
    --min-context-patches 48 --max-context-patches 96

cp ~/Desktop/polyphemus-sim/cache_balanced_cf/normalization_stats.json normalization_stats.json
venv/bin/python scratch/preflight.py ~/Desktop/polyphemus-sim/cache_balanced_cf

venv/bin/python train.py \
    --cache-path ~/Desktop/polyphemus-sim/cache_balanced_cf \
    --total-steps 5000 --batch-size 128 \
    --validation-interval 500 --log-interval 25

venv/bin/python scratch/smoke_report.py
```

---

## Tests

```bash
venv/bin/python -m pytest tests/ -v -s
```

`-s` keeps the `[DUMP]` lines, whose numbers catch silent numerical changes. Run
from the repository root and name `tests/`; a bare `pytest` also collects the
`polyphemus_sim` symlink's suite.

# Inference

The model contract this repository produces — the three spaces, the checkpoint
keys, the architecture, the attention mask, the risk transform, normalization,
the frozen index map, the decode and its reference constants — is specified once,
for the whole suite, in **`polyphemus-common/SPEC/inference.md`**. It is not restated
here: `polyphemus-common/scripts/check-no-copies.sh` fingerprints that specification and
fails on a second copy, whether it sits in a document or in a source comment.

- Repository: <https://github.com/0xdeadf1sh/polyphemus-common>
- Sibling checkout: `../polyphemus-common/SPEC/inference.md`
- The two risk spaces it depends on: `../polyphemus-common/SPEC/invariants.md` §4

What follows is only what is true of **this repository**.

## Where it is implemented here

| Concern | Where |
| --- | --- |
| Architecture, `forward`, the RoPE cache | `model.py` |
| Risk transform and its guards, the attention masks, the step-state spline, `assemble_quantiles` | `utils.py` |
| Per-channel normalize / denormalize | `normalization.py` |
| Single-window, rolling and what-if inference | `inference.py` |
| Dimensions and released defaults | `config.py` |
| The conformal fit and apply, and its region bins | `conformal.py`, `mondrian.py`, run by `calibrate_conformal.py` |
| Physical BG bounds | `polyphemus_sim/simulator.py`, through the symlinked checkout |

`inference.predict` and `inference.predict_rolling` implement the two recipes in
the specification; `predict_what_if` is `predict` with overrides. Each forecasts
the window's last `PREDICTION_PATCHES` patches, and a context patch flagged
`bg_masked` passes through as a CGM gap.

## Export

`exporters/modified_forward.py` holds the modified forward every target shares —
two inputs, the patches and an external struct mask; graph cut at `head_raw`;
three outputs — and `exporters/` lowers it through one partitioner per target:
`executorch_xnnpack.py`, `executorch_vulkan.py`, `litert_npu.py`.
`descriptor.py` writes the sidecar all three emit, and it is the only place the
decode constants leave this repository: the `kovatchev` block it stamps is what
the app decodes against, so an export is the moment a re-anchoring becomes real
for every consumer.

`head_weights.py` writes the BG head beside the artifact as a flat fp32 file, and
`hidden` — the trunk state of every patch — is the graph output it pairs with:
together they let a consumer rebuild the step states, reproduce `head_raw` outside
the graph, and adapt it without re-exporting. The export checks that reproduction
on every run.

An artifact, its descriptor and its head file are one unit. Ship them together,
from the same export run — nothing downstream can detect a mismatched pair.

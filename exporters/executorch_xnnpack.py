"""ExecuTorch XNNPACK (CPU fp32) exporter — the reference and the authority.

EMA checkpoint -> modified forward -> torch.export -> pte, BG head as a fp32 side file, plus the
descriptor. Verified on host: modified vs stock head_raw, lowered pte vs eager, head file vs hidden.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import shutil

import numpy as np
import torch

import config as cfg
import model as model_module
from data import (
    BG_MASKED_FEAT, MASKED_CHANNEL_POLICY_BLIND, blind_masked_doses,
    checkpoint_masked_channel_policy, zero_dose_fill,
)
from normalization import normalize, CHANNEL_NAMES
from utils import forecast_step_weights, last_bg_mgdl_from_context, time_of_day_decode_bins
from inference import _build_patches_tensor
from T1DMSIM.simulator import BG_CLAMP_MIN, BG_CLAMP_MAX

from exporters.modified_forward import (
    HeadRawForward, build_struct_mask,
    build_struct_mask_from_visible, load_model, window_labels, NEG_FILL,
)
from exporters.descriptor import build_descriptor, build_model_card, write_descriptor
from exporters.head_weights import write_head_weights

ENGINE = "executorch_xnnpack_fp32"
VERIFY_TOL = 1e-3
# same arithmetic reordered: tighter than the runtime gate, else a mismatched head still passes
HEAD_TOL = 1e-4


class Window:
    """One built export input: padded patches, additive mask, the forecast anchor.

    All set in :func:`build_representative_input`, so the modified and stock paths cannot describe
    different windows.
    """

    patches: torch.Tensor      # (1, T, PATCH_DIM)
    struct: torch.Tensor       # (T, T) additive
    bool_mask: torch.Tensor    # (T, T) bool
    anchor: torch.Tensor       # (1,) mg/dL, the last context step
    gaps: list                 # context patches flagged bg_masked, padded coordinates
    n_ctx: int
    T: int


def executorch_version() -> str:
    return importlib.metadata.version("executorch")


def dose_signals(n_steps: int) -> dict[str, np.ndarray]:
    """Two meals with their boluses plus daily basal, raw, in the bound layout's channels."""
    if cfg.INPUT_LAYOUT == 'curves':
        carb = np.zeros(n_steps, dtype=np.float64)
        carb[int(0.30 * n_steps):int(0.30 * n_steps) + 8] = 6.0     # ~48 g meal appearance
        carb[int(0.68 * n_steps):int(0.68 * n_steps) + 6] = 5.0
        insulin = np.full(n_steps, 0.02, dtype=np.float64)          # basal action
        insulin[int(0.30 * n_steps):int(0.30 * n_steps) + 10] += 0.25
        insulin[int(0.68 * n_steps):int(0.68 * n_steps) + 10] += 0.20
        return {'carb_intake': carb, 'insulin_combined': insulin}
    out = {name: np.zeros(n_steps, dtype=np.float64) for name in CHANNEL_NAMES[1:]}
    for frac, grams, gi, units in ((0.30, 48.0, 55.0, 2.5), (0.68, 30.0, 40.0, 2.0)):
        i = int(frac * n_steps)
        out['carb_g'][i], out['carb_gi'][i] = grams, gi
        out['bolus_u'][i], out['bolus_peak_min'][i], out['bolus_dur_h'][i] = units, 60.0, 4.6
    for i in range(int(0.1 * n_steps), n_steps, 288):
        out['basal_u'][i], out['basal_peak_min'][i], out['basal_dur_h'][i] = 18.0, 317.0, 73.0
    return out


def build_representative_input(
    stats: dict[str, dict[str, float]],
    n_ctx: int | None = None,
    seq_len: int | None = None,
    gaps=None,
    blind: bool = False,
) -> Window:
    """A plausible normalized fixed-T input from a synthetic BG series; no simulator needed. Uses
    the real training preprocessing, so patches/mask/mask-bit are construction-identical to a
    real run. Context is LEFT-PADDED so absolute RoPE positions match training; gaps names
    context patches with no CGM, in UNPADDED coordinates.
    """
    T = int(seq_len or cfg.MAX_SEQ_LEN)
    c = T - cfg.PREDICTION_PATCHES
    n_ctx = int(n_ctx or c)
    n_steps = n_ctx * cfg.PATCH_SIZE
    t = np.arange(n_steps, dtype=np.float64)
    # diurnal drift 90..170 mg/dL plus one gaussian meal excursion per simulated day
    bg = 120.0 + 30.0 * np.sin(2.0 * np.pi * t / max(288.0, n_steps / 7.0))
    for center, amp, width in ((0.35 * n_steps, 55.0, 18.0), (0.72 * n_steps, 40.0, 14.0)):
        bg += amp * np.exp(-0.5 * ((t - center) / width) ** 2)
    # no smoothing: bg clamped to physical range, rest floored at 0, as data._build_sample does
    signals = {'bg_absolute': np.clip(bg, BG_CLAMP_MIN, BG_CLAMP_MAX), **dose_signals(n_steps)}
    # CHANNEL_NAMES order comes from normalization; a channel added there raises here, not misplaced
    raw = np.stack([signals[name] for name in CHANNEL_NAMES], axis=-1).astype(np.float32)
    feats = normalize(raw, stats)                                       # (N, C) z-space
    # feat BG_MASKED_FEAT is the mask bit: a gap sets it here, the horizon in _build_patches_tensor
    assert len(CHANNEL_NAMES) == BG_MASKED_FEAT, (
        f"{len(CHANNEL_NAMES)} signal channels but bg_masked sits at feat "
        f"{BG_MASKED_FEAT}; the signal block is no longer feats [0, {BG_MASKED_FEAT})"
    )
    ctx = np.zeros((n_steps, cfg.N_INPUT_FEATURES), dtype=np.float32)
    ctx[:, :len(CHANNEL_NAMES)] = feats
    context = torch.from_numpy(ctx).reshape(n_ctx, cfg.PATCH_SIZE, cfg.N_INPUT_FEATURES)
    gaps = sorted(int(g) for g in (gaps or []))
    for g in gaps:
        for feat in cfg.NON_MASKABLE_FEATS:
            context[g, :, feat] = 0.0
        context[g, :, BG_MASKED_FEAT] = 1.0

    patches, _bool_unpadded = _build_patches_tensor(
        context, normalization_stats=stats,
    )                                                                   # (n_ctx+P, PATCH_DIM)
    if blind:
        masked = torch.zeros(patches.shape[0], dtype=torch.bool)
        masked[n_ctx:] = True
        blind_masked_doses(patches, masked, zero_dose_fill(stats))
    pad0 = c - n_ctx
    if pad0 > 0:
        pad = torch.zeros(pad0, cfg.PATCH_DIM, dtype=patches.dtype)
        patches = torch.cat([pad, patches], dim=0)                      # (T, PATCH_DIM)

    gaps_abs = [g + pad0 for g in gaps]
    visible, is_pad = window_labels(n_ctx, gaps_abs, T)
    struct = build_struct_mask_from_visible(visible, is_pad, dtype=torch.float32)

    w = Window.__new__(Window)
    w.patches = patches.unsqueeze(0).float()
    w.struct = struct
    w.bool_mask = (struct == 0.0)
    w.anchor = last_bg_mgdl_from_context(context, stats).float().reshape(1)
    w.gaps = gaps_abs
    w.n_ctx = n_ctx
    w.T = T
    return w


def stock_head_raw(model, w: Window) -> torch.Tensor:
    """STOCK forward's internal head_raw — bool mask — on the same window.
    head_raw is a forward local; assemble_quantiles is swapped for a capturing shim to catch it.
    """
    captured: dict[str, torch.Tensor] = {}
    orig = model_module.assemble_quantiles

    def _cap(head_raw, *a, **k):
        captured["head_raw"] = head_raw.detach().clone()
        return orig(head_raw, *a, **k)

    model_module.assemble_quantiles = _cap
    try:
        with torch.no_grad():
            model(w.patches, w.bool_mask, w.anchor)
    finally:
        model_module.assemble_quantiles = orig
    return captured["head_raw"]


def eager_time_logits(model, w: Window) -> torch.Tensor:
    """Stock forward's per-patch time-probe logits — the reference for the exported time_logits."""
    with torch.no_grad():
        _q, _m, time_pred = model(w.patches, w.bool_mask, w.anchor, return_time=True)
    assert time_pred is not None, "eager forward returned time_pred=None (probe absent)"
    return time_pred


def head_from_hidden(
    head_path: str, block: dict, hidden: torch.Tensor,
) -> torch.Tensor:
    """head_raw rebuilt from hidden + the flat head file — the on-device decode, in miniature.

    Nodes are the last PREDICTION_PATCHES + 1 patches of hidden; B-spline step weights, then the
    head file's SiLU MLP.
    """
    buf = np.fromfile(head_path, dtype="<f4")
    off = 0
    ten: dict[str, torch.Tensor] = {}
    for spec in block["tensors"]:
        n = int(np.prod(spec["shape"]))
        ten[spec["name"]] = torch.from_numpy(
            buf[off:off + n].astype(np.float32).reshape(spec["shape"]).copy()
        )
        off += n
    assert off == buf.size, f"head file has {buf.size} floats, tensors account for {off}"

    B, T, D = hidden.shape
    S, P = cfg.PATCH_SIZE, cfg.PREDICTION_PATCHES
    nodes = hidden[:, T - P - 1:]                                       # (B, P+1, D)
    weights = forecast_step_weights().to(hidden.dtype)
    h = torch.einsum('rn,bnd->brd', weights, nodes).view(B, P, S, D)
    for name in ("l0", "l1"):
        h = torch.nn.functional.silu(
            torch.nn.functional.linear(h, ten[f"{name}.weight"], ten[f"{name}.bias"])
        )
    return torch.nn.functional.linear(h, ten["l2.weight"], ten["l2.bias"])


def export_pte(wrapper, w: Window, out_path: str) -> dict:
    """Export and lower to ExecuTorch XNNPACK -> ``out_path``; returns the op-support census."""
    from executorch.exir import to_edge_transform_and_lower
    from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner

    ensure_flatc()
    with torch.no_grad():
        ep = torch.export.export(
            wrapper, (w.patches, w.struct), strict=False,
        )
    lowered = to_edge_transform_and_lower(ep, partitioner=[XnnpackPartitioner()])
    et_prog = lowered.to_executorch()
    with open(out_path, "wb") as f:
        f.write(et_prog.buffer)
    return _census(lowered)


def ensure_flatc() -> None:
    """A venv invocation leaves flatc off PATH; point FLATC_EXECUTABLE at the bundled binary."""
    if not os.environ.get("FLATC_EXECUTABLE"):
        import sys
        import importlib.util
        cands = [os.path.join(sys.prefix, "bin", "flatc")]
        spec = importlib.util.find_spec("executorch")
        for loc in (getattr(spec, "submodule_search_locations", None) or []):
            cands.append(os.path.join(loc, "data", "bin", "flatc"))
        for cand in cands:
            if os.path.isfile(cand):
                os.environ["FLATC_EXECUTABLE"] = os.path.abspath(cand)
                break


def _census(lowered) -> dict:
    """Which ops stayed on the portable CPU runtime, undelegated."""
    info = {"non_delegated_ops": []}
    try:
        edm = lowered.exported_program().graph_module
        delegated = total = 0
        for node in edm.graph.nodes:
            if node.op == "call_function":
                name = getattr(node.target, "_name", str(node.target))
                if "executorch_call_delegate" in str(node.target):
                    delegated += 1
                elif name.startswith("aten") or "aten" in name:
                    total += 1
                    info["non_delegated_ops"].append(name)
        info["delegate_calls"] = delegated
        info["non_delegated_count"] = len(info["non_delegated_ops"])
    except Exception as exc:  # introspection is best-effort only
        info["introspection_error"] = repr(exc)
    return info


def run_pte_outputs(pte_path: str, patches, struct) -> list:
    """Run the ``.pte`` -> outputs in order: ``[head_raw, time_logits, hidden]``."""
    args = [patches.contiguous(), struct.contiguous()]
    try:
        from executorch.runtime import Runtime
        rt = Runtime.get()
        program = rt.load_program(pte_path)
        method = program.load_method("forward")
        outs = method.execute(args)
    except Exception:
        from executorch.extension.pybindings.portable_lib import _load_for_executorch
        module = _load_for_executorch(pte_path)
        outs = module.forward(args)
    return [o if isinstance(o, torch.Tensor) else torch.as_tensor(o) for o in outs]


def write_time_head_golden(model, w: Window, out_path: str) -> None:
    """Rust decode golden for utils.time_of_day_resultant. Each row pairs a logit vector with
    softmax probs and resultant (hour, R), gating the Rust port against this geometry. Rows mix
    real per-patch logits with synthetic ones (one-hot, uniform, bimodal, wrap-around).
    """
    n = cfg.TIME_PROBE_N_BINS
    real = eager_time_logits(model, w)[0]                              # (P, n_bins)

    rows_logits: list[tuple[str, list[float]]] = []
    for p in range(min(cfg.PREDICTION_PATCHES, real.shape[0])):
        rows_logits.append((f"model_slot{p}", real[p].tolist()))

    def onehot(k, hi=8.0):
        v = [0.0] * n
        v[k] = hi
        return v
    rows_logits += [
        # uniform/antipodal are R->0 sentinels; hour there is cancellation noise, gate on R >= eps
        ("uniform_zeros", [0.0] * n),
        ("antipodal_0_6", [3.0 if k in (0, 6) else 0.0 for k in range(n)]),
        ("onehot_bin0", onehot(0)),
        ("onehot_bin6", onehot(6)),
        ("onehot_bin11_wrap", onehot(11)),
        ("bimodal_0_3", [3.0 if k in (0, 3) else 0.0 for k in range(n)]),
        ("adjacent_11_0_wrap", [2.5 if k in (11, 0) else 0.0 for k in range(n)]),
        ("ramp", [0.30 * k for k in range(n)]),
        ("neg_sharp_bin3", [(-4.0 if k != 3 else 4.0) for k in range(n)]),
    ]

    R_DEGEN_EPS = 1e-6
    rows = []
    for name, logits in rows_logits:
        lg = torch.tensor(logits, dtype=torch.float32)
        probs = torch.softmax(lg, dim=-1)
        hour, R = time_of_day_decode_bins(lg, n)
        Rv = float(R.item())
        rows.append({
            "name": name,
            "logits": [float(x) for x in logits],
            "probs": [float(x) for x in probs.tolist()],
            "hour": float(hour.item()),
            "R": Rv,
            # hour is meaningful only where R is non-degenerate; at R~0 it is FP noise
            "hour_defined": Rv >= R_DEGEN_EPS,
        })

    centers = [(k + 0.5) * (24.0 / n) for k in range(n)]
    doc = {
        "_comment": "Golden for the Rust time-probe decode. Reproduce softmax + "
                    "utils.time_of_day_resultant/decode_bins: probs=softmax(logits); "
                    "res=sum_k probs[k]*(cos th_k, sin th_k), th_k=2*pi*center_hours[k]/24; "
                    "hour=(atan2(sin,cos) mod 2pi)*24/2pi; R=hypot(cos,sin).",
        "n_bins": n,
        "bin_hours": cfg.TIME_PROBE_BIN_HOURS,
        "bin_centers_hours": centers,
        "reduction": "row 0, the first forecast patch, for the app's "
                     "current-hour belief",
        "hour_tol": 1e-3,
        "R_tol": 1e-4,
        "R_degenerate_eps": R_DEGEN_EPS,
        "hour_note": "assert hour (circular, mod 24) only where hour_defined is true; "
                     "at R<R_degenerate_eps the resultant vanishes and hour is FP-noise.",
        "rows": rows,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(doc, f, indent=2)
        f.write("\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="ExecuTorch XNNPACK exporter for T1DMAI")
    ap.add_argument("--checkpoint", required=True, help="path to the trained .pt checkpoint")
    ap.add_argument("--model-id", default="t1dmai_best")
    ap.add_argument("--out-dir", default="exported", help="directory to write the artifact and its descriptor into")
    ap.add_argument("--work-dir", default=None, help="where to write the .pte before copy")
    ap.add_argument("--seq-len", type=int, default=None,
                    help="fixed graph length T (default MAX_CONTEXT_PATCHES + "
                         "PREDICTION_PATCHES). A shorter T is a cheaper artifact with "
                         "a shorter memory; its descriptor reports the context it accepts.")
    ap.add_argument("--golden", default=None,
                    help="write the Rust time-probe decode golden to this path "
                         "(default: skip — the golden is per-ARCHITECTURE, not per-model, "
                         "so exporting several checkpoints must not keep rewriting it)")
    args = ap.parse_args()

    et_ver = executorch_version()
    print(f"[env] executorch=={et_ver}  torch=={torch.__version__}")

    model, ck = load_model(args.checkpoint)
    stats = ck["normalization_stats"]
    policy = checkpoint_masked_channel_policy(ck)
    blind = policy == MASKED_CHANNEL_POLICY_BLIND
    wrapper = HeadRawForward(model).eval()

    T = int(args.seq_len or cfg.MAX_SEQ_LEN)
    c = T - cfg.PREDICTION_PATCHES
    m = cfg.PREDICTION_PATCHES
    print(f"[input] layout={cfg.INPUT_LAYOUT} masked_channel_policy={policy}")

    # one geometry twice: a gap-free context, and one with a CGM gap flagged in the bit
    w_fc = build_representative_input(stats, seq_len=T, blind=blind)
    w_gap = build_representative_input(
        stats, seq_len=T, gaps=list(range(c // 2, c // 2 + 4)), blind=blind)
    print(f"[input] T={T} patches={tuple(w_fc.patches.shape)} "
          f"struct={tuple(w_fc.struct.shape)} gap patches={w_gap.gaps}")

    # the struct builder must equal the stock create_attention_mask, no pad
    from utils import create_attention_mask
    stock_bool = create_attention_mask(c, cfg.PREDICTION_PATCHES)
    struct_stock = torch.where(
        stock_bool, torch.zeros(T, T), torch.full((T, T), NEG_FILL)
    )
    assert torch.equal(build_struct_mask(c, T), struct_stock), (
        "build_struct_mask disagrees with the stock create_attention_mask"
    )

    hr_shape = (1, m, cfg.PATCH_SIZE, 1 + 2 * cfg.N_SPREADS)
    tl_shape = (1, m, cfg.TIME_PROBE_N_BINS)
    hd_shape = (1, T, cfg.D_MODEL)

    # (1) modified (additive struct) vs stock (bool mask)
    deltas: dict[str, float] = {}
    for name, w in (("forecast", w_fc), ("gap", w_gap)):
        with torch.no_grad():
            hr_mod, tl_mod, hd_mod = wrapper(w.patches, w.struct)
        assert hr_mod.shape == hr_shape, f"{name}: head_raw {tuple(hr_mod.shape)} != {hr_shape}"
        assert tl_mod.shape == tl_shape, f"{name}: time_logits {tuple(tl_mod.shape)} != {tl_shape}"
        assert hd_mod.shape == hd_shape, f"{name}: hidden {tuple(hd_mod.shape)} != {hd_shape}"
        hr_stock = stock_head_raw(model, w)
        d = float((hr_mod - hr_stock).abs().max())
        deltas[f"struct_{name}"] = d
        print(f"[verify] modified vs stock head_raw ({name:8s})     max|Δ| = {d:.3e}")

    # export + lower: two inputs, three outputs
    work_dir = args.work_dir or args.out_dir
    os.makedirs(work_dir, exist_ok=True)
    pte_name = f"{args.model_id}.xnnpack.pte"
    pte_work = os.path.join(work_dir, pte_name)
    op_info = export_pte(wrapper, w_fc, pte_work)
    print(f"[export] wrote {pte_work} ({os.path.getsize(pte_work)} bytes)")
    print(f"[export] op-support: {op_info}")

    # head side file: the adapter seam
    os.makedirs(args.out_dir, exist_ok=True)
    head_name = f"{args.model_id}.head.bin"
    head_path = os.path.join(args.out_dir, head_name)
    head_block = write_head_weights(model, head_path)
    print(f"[head] wrote {head_path} ({head_block['bytes']} bytes, "
          f"sha256={head_block['sha256'][:12]}…)")

    # (2) .pte vs eager modified, on BOTH windows
    for name, w in (("forecast", w_fc), ("gap", w_gap)):
        outs = run_pte_outputs(pte_work, w.patches, w.struct)
        assert len(outs) == 3, (
            f"expected 3 .pte outputs (head_raw, time_logits, hidden), got {len(outs)}"
        )
        hr_pte = outs[0].reshape(hr_shape)
        tl_pte = outs[1].reshape(tl_shape)
        hd_pte = outs[2].reshape(hd_shape)
        with torch.no_grad():
            hr_mod, _tl_mod, _hd_mod = wrapper(w.patches, w.struct)
        deltas[f"pte_{name}"] = float((hr_pte - hr_mod).abs().max())
        print(f"[verify] pte vs eager head_raw     ({name:8s})     max|Δ| = "
              f"{deltas[f'pte_{name}']:.3e}")

        tl_eager = eager_time_logits(model, w)
        deltas[f"time_{name}"] = float((tl_pte - tl_eager).abs().max())
        print(f"[verify] pte vs eager time_logits  ({name:8s})     max|Δ| = "
              f"{deltas[f'time_{name}']:.3e}")

        # (3) the head side file reproduces head_raw from the graph's own hidden
        hr_head = head_from_hidden(head_path, head_block, hd_pte)
        deltas[f"head_{name}"] = float((hr_head - hr_pte).abs().max())
        print(f"[verify] head file vs pte head_raw ({name:8s})     max|Δ| = "
              f"{deltas[f'head_{name}']:.3e}")

    # padded-context sanity: the shortest context the artifact accepts
    w16 = build_representative_input(stats, n_ctx=cfg.MIN_CONTEXT_PATCHES, seq_len=T, blind=blind)
    o16 = run_pte_outputs(pte_work, w16.patches, w16.struct)
    finite16 = bool(all(torch.isfinite(o).all() for o in o16))
    print(f"[verify] padded n_ctx={cfg.MIN_CONTEXT_PATCHES} pte outputs finite = {finite16}")

    # Rust decode golden for the time probe, opt-in
    golden_path = args.golden
    if golden_path:
        write_time_head_golden(model, w_fc, golden_path)
        print(f"[golden] wrote {golden_path}")

    # descriptor
    desc = build_descriptor(
        model_id=args.model_id, engine=ENGINE, executorch_version=et_ver,
        artifact_filename=pte_name, normalization_stats=stats, masked_channel_policy=policy,
        precision="fp32", model_card=build_model_card(model, ck), head=head_block, seq_len=T,
        spread_tie_beta=float(model.spread_tie_beta),
    )
    # named after the artifact: several models share one out-dir; ModelStore globs *.descriptor.json
    desc_path = os.path.join(args.out_dir, f"{args.model_id}.xnnpack.descriptor.json")
    write_descriptor(desc, desc_path)
    print(f"[descriptor] wrote {desc_path}")

    # copy the artifact into out-dir if it was built elsewhere
    pte_final = os.path.join(args.out_dir, pte_name)
    if os.path.abspath(pte_work) != os.path.abspath(pte_final):
        shutil.copy2(pte_work, pte_final)
    print(f"[artifact] {pte_final}")

    ok = finite16 and all(
        v < (HEAD_TOL if k.startswith("head_") else VERIFY_TOL) for k, v in deltas.items()
    )
    print(f"\nRESULT: {'SUCCESS' if ok else 'FAIL'}")
    print(f"  executorch_version = {et_ver}")
    print(f"  pte                = {pte_final}")
    print(f"  head               = {head_path}")
    print(f"  descriptor         = {desc_path}")
    print(f"  golden             = {golden_path or 'skipped (--golden)'}")
    for k in sorted(deltas):
        print(f"  {k:18s} = {deltas[k]:.3e}")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

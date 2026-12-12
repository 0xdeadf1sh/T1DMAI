import torch
import torch.nn as nn

from exporters.descriptor import build_descriptor, build_model_card


class _TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(3, 4)


def _pretrained_ckpt() -> dict:
    return {
        "step": 87000,
        "val_history": [
            {"step": 86000, "bg_rmse_30": 99.0},
            {
                "step": 87000,
                "bg_rmse_30": 12.1919, "bg_rmse_60": 22.5888, "bg_rmse_120": 32.0049,
                "evalfix_mard@30": 6.0748, "evalfix_mard@60": 11.5741,
                "evalfix_mard@120": 16.4332,
                "evalfix_clarke_A@30": 98.5, "clarke_AB_pct": 99.9, "tod_mae_h": 0.61,
            },
        ],
    }




def _unit_stats() -> dict:
    from normalization import CHANNEL_NAMES
    return {c: {"mean": 0.0, "std": 1.0} for c in CHANNEL_NAMES}


def test_the_inputs_block_names_the_layout_policy_and_every_channel_transform():
    """Polyphemus builds the patch row from this block alone; feat order is the list order."""
    import config as cfg
    from normalization import (
        CHANNEL_NAMES, LOG_RATIO_REFS, RISK_SPACE_CHANNELS, SPARSE_LOG1P_CHANNELS,
    )

    stats = {**_unit_stats(), "stray": {"mean": 0.0, "std": 1.0}}
    desc = build_descriptor(
        model_id="m", engine="e", executorch_version="1.3.1",
        artifact_filename="m.pte", normalization_stats=stats, masked_channel_policy="blind",
        spread_tie_beta=1.0,
    )
    inputs = desc["inputs"]
    print(f"[DUMP] inputs={inputs}")

    assert inputs["layout"] == cfg.INPUT_LAYOUT
    assert inputs["masked_channel_policy"] == "blind"
    assert [c["name"] for c in inputs["channels"]] == list(CHANNEL_NAMES)
    assert len(inputs["channels"]) + 1 == desc["geometry"]["N_INPUT_FEATURES"]
    assert list(desc["normalization_stats"]) == list(CHANNEL_NAMES), "a stray stat must not ship"
    for c in inputs["channels"]:
        name = c["name"]
        if name in RISK_SPACE_CHANNELS:
            assert c == {"name": name, "transform": "kovatchev"}
        elif name in SPARSE_LOG1P_CHANNELS:
            assert c == {"name": name, "transform": "log1p"}
        else:
            assert c == {"name": name, "transform": "log_ratio", "ref": LOG_RATIO_REFS[name]}


def test_model_card_reads_last_val_history_entry():
    card = build_model_card(_TinyModel(), _pretrained_ckpt())
    rm = card["reference_metrics"]
    print(f"[DUMP] sim card: step={card['val_step']} rmse={rm['rmse_mgdl']}")

    assert card["param_count"] == 16
    assert card["val_step"] == 87000, "must read the LAST entry, not the first"
    assert rm["source"] == "sim-validation"
    assert rm["rmse_mgdl"] == [12.1919, 22.5888, 32.0049]
    assert rm["mard_pct"] == [6.0748, 11.5741, 16.4332]
    assert rm["clarke_ab_pct"] == 99.9
    # absent keys degrade to None rather than aborting the export
    assert rm["clarke_a_pct"] == [98.5, None, None]
    assert rm["coverage90"] == [None, None, None]






def test_descriptor_kovatchev_block_tracks_the_live_transform():
    """Descriptor is the Rust runtime's only source for f/f_inv; stale = wrong decode."""
    from utils import _KOVATCHEV_SCALE, _KOVATCHEV_OFFSET, _KOVATCHEV_POWER, kovatchev_f
    from polyphemus_sim.simulator import BG_CLAMP_MIN, BG_CLAMP_MAX

    kov = build_descriptor(
        model_id="m", engine="e", executorch_version="1.3.1",
        artifact_filename="m.pte", normalization_stats=_unit_stats(),
        masked_channel_policy="announced", spread_tie_beta=1.0,
    )["kovatchev"]
    print(f"[DUMP] kovatchev={kov}")

    assert kov["SCALE"] == _KOVATCHEV_SCALE
    assert kov["POWER"] == _KOVATCHEV_POWER
    assert kov["OFFSET"] == _KOVATCHEV_OFFSET
    assert kov["BG_CLAMP_MIN"] == BG_CLAMP_MIN and kov["BG_CLAMP_MAX"] == BG_CLAMP_MAX
    f_lo = float(kovatchev_f(torch.tensor([float(BG_CLAMP_MIN)])).item())
    f_hi = float(kovatchev_f(torch.tensor([float(BG_CLAMP_MAX)])).item())
    assert abs(kov["RISK_CLAMP_MIN"] - f_lo) < 1e-6
    assert abs(kov["RISK_CLAMP_MAX"] - f_hi) < 1e-6


def test_descriptor_drops_the_retired_head_constants_and_names_the_decoder(tmp_path):
    """The Rust runtime reads the descriptor alone; a leftover head constant would still parse."""
    import config as cfg
    from exporters.head_weights import write_head_weights
    from model import Polyphemus

    torch.manual_seed(0)
    block = write_head_weights(Polyphemus(), str(tmp_path / "m.head.bin"))
    desc = build_descriptor(
        model_id="m", engine="e", executorch_version="1.3.1",
        artifact_filename="m.pte", normalization_stats=_unit_stats(),
        masked_channel_policy="announced", head=block, spread_tie_beta=1.0,
    )
    stale = sorted(k for k in desc["constants"] if k.startswith("BG_HEAD_"))
    head = desc["head"]
    print(f"[DUMP] head decoder={head['decoder']} out_dim={head['out_dim']} "
          f"tensors={[t['name'] for t in head['tensors']]}")

    assert stale == [], f"retired head constants still in the descriptor: {stale}"
    assert head["decoder"] == "learned-step-weights"
    assert head["out_dim"] == 1 + 2 * cfg.N_SPREADS
    assert [t["name"] for t in head["tensors"]] == [
        "l0.weight", "l0.bias", "l1.weight", "l1.bias", "l2.weight", "l2.bias", "step_weight",
        "spread_growth"]
    assert head["tensors"][-2]["shape"] == [
        cfg.PREDICTION_PATCHES * cfg.PATCH_SIZE, cfg.PREDICTION_PATCHES + 1]
    assert head["tensors"][-1]["shape"] == [
        cfg.PREDICTION_PATCHES * cfg.PATCH_SIZE, 2 * cfg.N_SPREADS]
    assert desc["io"]["output_hidden"]["name"] == "hidden"
    assert desc["arch_version"] == cfg.ARCH_VERSION

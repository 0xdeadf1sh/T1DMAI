"""Everything the GUI remembers between frames, in one mutable ``GUIState`` passed by reference.

Threading: ``gui._run_prediction_async`` (worker thread) writes ``is_computing``,
``status_message`` and ``prediction.*``; main loop reads them per frame. Atomic write, no lock.
"""

import copy
import numpy as np
import torch
from dataclasses import dataclass, field
from typing import Any


TOOL_NONE = 'none'
TOOL_CURVE_EDITOR = 'curve_editor'
TOOL_PENCIL = 'pencil'
TOOL_MEAL_BUILDER = 'meal_builder'
TOOL_BOLUS_BUILDER = 'bolus_builder'
TOOL_SCENARIO = 'scenario'


EVENT_KIND_JUICE = 'juice'
EVENT_KIND_FAST_INSULIN = 'fast_insulin'
EVENT_KIND_BASAL_INSULIN = 'basal_insulin'
EVENT_KIND_MEAL = 'meal'

MEAL_NAMES = ('breakfast', 'lunch', 'dinner', 'snack')


@dataclass
class Event:
    """Intervention template compiled to CurveEvents at prediction time.

    ``time_offset_min``: minutes from the prediction-zone start. ``magnitude``: kind's
    natural unit (g carbs, U insulin). ``fast_frac``: splits a meal's carbs fast/slow.
    """
    kind: str
    time_offset_min: float
    magnitude: float
    fast_frac: float = 0.5
    name: str = ''


@dataclass
class CurveEvent:
    """One user-placed raised-cosine bell in the prediction zone, zero outside its tails.

    Positions are ABSOLUTE patch units from the start of the context window, so they stay put
    when a roll extends the prediction zone.
    """
    channel: int       # display channel (1=carbs, 2=insulin)
    left_patch: float   # absolute patch position of left tail
    peak_patch: float   # absolute patch position of peak
    right_patch: float  # absolute patch position of right tail
    amplitude: float    # peak raw value in channel native units

    def auc_raw(self, n_ctx: int, n_pred_patches: int, patch_size: int) -> float:
        """Area under the curve in raw units: total grams, or units of insulin."""
        from gui import _curve_event_to_raw_values
        vals = _curve_event_to_raw_values(self, n_ctx, n_pred_patches, patch_size)
        return float(vals.sum())


@dataclass
class PencilStroke:
    """One freehand announced-dose stroke, as parallel ``xs`` / ``ys`` samples.

    ``xs``: ABSOLUTE patch positions, like ``CurveEvent``. ``ys``: raw doses (g/5min carbs,
    U/5min insulin), resampled/smoothed at compile time; 0 outside ``xs``.
    """
    channel: int             # display channel (1=carbs, 2=insulin)
    xs: list[float] = field(default_factory=list)   # absolute patch positions
    ys: list[float] = field(default_factory=list)   # raw values (g/5min or U/5min)


def dose_painting_enabled(policy: str) -> bool:
    """False under ``blind``: those channels were pinned at the no-dose fill throughout
    training, so a painted override is silently inert rather than merely weak."""
    from data import MASKED_CHANNEL_POLICY_BLIND
    return policy != MASKED_CHANNEL_POLICY_BLIND


@dataclass
class EvalResult:
    """One Eval-vs-Sim run: the model's BG forecast against the simulator's later truth.

    ``eval_at_patch`` is the ABSOLUTE patch where the evaluated window starts — where the
    prediction zone sat at eval time.
    """
    mae: float = 0.0          # mean absolute error  (mg/dL)
    rmse: float = 0.0         # root mean squared error  (mg/dL)
    bias: float = 0.0         # mean signed error (pred − truth)  (mg/dL)
    max_abs: float = 0.0      # worst |pred − truth| over the window (mg/dL)
    horizon_h: float = 0.0
    n_steps: int = 0
    pred_bg: np.ndarray | None = None
    truth_bg: np.ndarray | None = None
    eval_at_patch: int = 0


@dataclass
class PredictionResult:
    """The latest BG quantile forecast, risk-space quantiles already inverted to mg/dL.

    ``P`` is ``PREDICTION_PATCHES``, or ``n_rolls ×`` that after a rolling forecast.
    """
    median_bg: np.ndarray | None = None     # (P*S,) headline BG forecast (mg/dL)
    bands: np.ndarray | None = None         # (P, S, N_QUANTILES) per-τ band edges (mg/dL)
    n_rolls: int = 1                        # number of rolls for extended prediction
    is_what_if: bool = False                # whether this is an input-perturbation what-if
    overrides_raw: dict[int, np.ndarray] | None = None  # raw doses announced in the pred zone
    # Time-of-day probe (gui._decode_tod), diagnostic only; None when off or decode failed
    tod_pred_hour: float | None = None      # model-decoded prediction-origin hour-of-day, [0, 24)
    tod_confidence: float | None = None     # resultant length R, [0,1], higher = more confident
    tod_bin_probs: np.ndarray | None = None  # (P, TIME_PROBE_N_BINS) belief; None if probe off
    # attribution.Attribution for this forecast; None if off or failed
    attribution: Any = None


class GUIState:
    def __init__(self) -> None:
        # Per-channel, zipped with gui.CHANNEL_COLORS for sidebar toggles; short list drops toggles
        self.channel_visible: list[bool] = [True, True, True]
        self.channel_names: list[str] = [
            'Blood Glucose', 'Carbs', 'Insulin',
        ]

        self.active_tool: str = TOOL_NONE
        self.selected_channel: int = -1       # which channel is selected for editing

        # {0=carbs,1=insulin: (P,S) NORMALIZED}; predict_what_if input, BG excluded
        self.overrides: dict[int, np.ndarray] = {}

        self.prediction: PredictionResult = PredictionResult()
        self.prediction_rolls: int = 1        # number of prediction-horizon-long rolls

        self.context: torch.Tensor | None = None  # (n_ctx, PATCH_SIZE, N_INPUT_FEATURES)
        self.patient_seed: int = 42
        self.patient_summary: dict[str, str] | None = None
        self.bg_raw: np.ndarray | None = None  # raw BG for context region (mg/dL)
        self.context_raw: np.ndarray | None = None  # raw (n_ctx*PATCH_SIZE, N_INPUT_FEATURES)
        self.norm_stats: dict | None = None
        self.last_bg: float = 100.0           # last observed BG before prediction zone
        self.sim_start_hour: float = 0.0      # hour-of-day at first context timestep
        self.sim_start_day: int = 0            # day index at first context timestep
        # Live simulator: "Sim Fwd" advances truth in place, appends patches; None until loaded
        self.sim: Any = None

        # display channel being edited: 1=Carbs, 2=Insulin (BG is not editable)
        self.selected_edit_channel: int = 1

        self.view_start_patch: float = 0.0    # leftmost visible patch index
        self.view_end_patch: float = 100.0    # rightmost visible patch index
        self.y_scale_left: tuple[float, float] = (0.0, 400.0)   # (min, max) for left axis
        self.y_scale_right: tuple[float, float] = (0.5, 2.5)    # secondary axis

        self.cursor_patch: float = -1.0       # cursor position in patch units
        self.is_computing: bool = False       # model inference in progress
        self.status_message: str = "Ready"
        self.mode_label: str = "Standard"
        self.active_band_label: str = ""

        self.curve_events: list[CurveEvent] = []
        self.selected_event_idx: int = -1
        self.dragging_point: str | None = None  # 'peak', 'left', 'right', or None

        # Coexists with CurveEvents; compiles to doses that SUM (_compile_overrides_from_edits)
        self.pencil_strokes: list[PencilStroke] = []

        # juice/meal/bolus templates -> CurveEvents at predict time (_events_to_curve_events)
        self.events: list[Event] = []
        self.events_panel_visible: bool = True

        self.basal_rate_delta: float = 0.0    # U/h (can be negative)

        self.builder_time_patch: float = -1.0  # where user clicked for event time
        self.builder_params: dict[str, Any] = {}

        # Independent of prediction; survives Predict/Sim Fwd/Reset, cleared on New Patient
        self.last_eval: EvalResult | None = None

        # Cosmetic only — the prediction tensors are never modified.
        self.smooth_mu: bool = True
        self.smooth_band: bool = True

        self.screenshot_count: int = 0

        # checkpoint's stored_masked_channel_policy; 'blind' -> zero_dose_fill, painting disabled
        self.masked_channel_policy: str = 'announced'

        # inference.predict inputs for on-screen forecast, re-aim maps w/o rerun; None until run
        self.last_forward: dict[str, Any] | None = None

        # Off by default, costs an extra grad forward; attn_layer -1 = all layers rolled up
        self.attn_overlay_visible: bool = False
        self.attn_layer: int = -1

    def set_override(self, channel: int, values: np.ndarray) -> None:
        """``channel`` 0=carbs, 1=insulin; ``values`` ``(P, PATCH_SIZE)`` normalized."""
        assert values.ndim == 2, f"Override must be 2D (patches, timesteps), got {values.shape}"
        self.overrides[channel] = values.copy()

    def clear_overrides(self) -> None:
        self.overrides.clear()
        self.curve_events.clear()
        self.pencil_strokes.clear()
        self.events.clear()
        self.basal_rate_delta = 0.0
        self.selected_event_idx = -1
        self.dragging_point = None
        self.prediction.is_what_if = False
        self.mode_label = "Standard"

    def has_overrides(self) -> bool:
        return len(self.overrides) > 0

    def has_edits(self) -> bool:
        return (len(self.curve_events) > 0
                or len(self.pencil_strokes) > 0
                or len(self.events) > 0
                or self.basal_rate_delta != 0.0)

    def n_ctx(self) -> int:
        """Context length in patches, 0 when no patient is loaded."""
        return int(self.context.shape[0]) if self.context is not None else 0

    def set_tool(self, tool: str) -> None:
        self.active_tool = tool
        if tool == TOOL_NONE:
            self.builder_time_patch = -1.0
            self.builder_params = {}

    def toggle_channel(self, channel: int) -> None:
        if 0 <= channel < len(self.channel_visible):
            self.channel_visible[channel] = not self.channel_visible[channel]

    def toggle_all_channels(self) -> None:
        """Any visible → hide all; all hidden → show all."""
        if any(self.channel_visible):
            self.channel_visible = [False] * len(self.channel_visible)
        else:
            self.channel_visible = [True] * len(self.channel_visible)

    def cycle_edit_channel(self, delta: int = 1) -> None:
        """Cycle ``selected_edit_channel`` over the paintable channels.

        Display channel 0 is BG, the model's forecast and the only non-editable one; the rest
        come off ``channel_names``, so a channel added to that table is reachable here.
        """
        editable = list(range(1, len(self.channel_names)))
        try:
            idx = editable.index(self.selected_edit_channel)
        except ValueError:
            idx = 0
        idx = (idx + delta) % len(editable)
        self.selected_edit_channel = editable[idx]

    def get_predicted_tir(self) -> float | None:
        """Fraction of the median BG forecast inside 70–180 mg/dL, [0, 1]; None with no forecast."""
        if self.prediction.median_bg is None:
            return None
        bg = self.prediction.median_bg
        # 70.0 / 180.0 == train.py's BG_TARGET_LO / BG_TARGET_HI, literal to avoid the import
        in_range = np.sum((bg >= 70.0) & (bg <= 180.0))
        return float(in_range / len(bg))

    def get_mean_uncertainty(self) -> float | None:
        """Mean half-width ``(q_hi − q_lo)/2`` of the OUTERMOST quantile pair, mg/dL; None with
        no bands."""
        bands = self.prediction.bands
        if bands is None or bands.shape[-1] < 2:
            return None
        half = (bands[..., -1] - bands[..., 0]) * 0.5
        return float(np.mean(half))

    def get_max_uncertainty(self) -> float | None:
        """Max half-width of the outermost quantile pair, mg/dL."""
        bands = self.prediction.bands
        if bands is None or bands.shape[-1] < 2:
            return None
        half = (bands[..., -1] - bands[..., 0]) * 0.5
        return float(np.max(half))

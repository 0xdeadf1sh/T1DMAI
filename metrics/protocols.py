"""The fixed forecast protocol and the d axis every horizon figure is reported on.

forecast: the trailing PREDICTION_PATCHES, scored vs persistence.
d = patches from the last observed patch, 1..PREDICTION_PATCHES; never pool over d."""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from config import (                                     # noqa: E402
    PATCH_SIZE, PREDICTION_PATCHES, MAX_CONTEXT_PATCHES, MIN_CONTEXT_PATCHES,
    _PATCHES_PER_HOUR,
)

GRID_MIN = 5                                  # minutes
SPAN_STEPS = PREDICTION_PATCHES * PATCH_SIZE  # steps in one forecast horizon


# Selection thresholds, UNSET: no reference pretrain to measure a level against; fails closed.
THRESHOLDS: dict[str, float] = {}


def threshold(name: str) -> float:
    """The selection threshold named ``name``, or a loud failure — a default here is a guess."""
    if name in THRESHOLDS:
        return THRESHOLDS[name]
    raise LookupError(
        f"threshold '{name}' is UNSET: no reference pretrain exists yet, so "
        f"there is no run to read it from. Measure it, then add it to "
        f"protocols.THRESHOLDS — do not substitute an estimate."
    )


@dataclass(frozen=True)
class Protocol:
    """One fixed evaluation protocol: a mask rule, a column namespace, a baseline."""
    name: str
    prefix: str                # column-name prefix ('' keeps the historical names)
    baseline: str              # the ONLY baseline this protocol may be scored against
    sided: str

    def __str__(self) -> str:                       # pragma: no cover - display only
        return self.name


FORECAST = Protocol(
    name='forecast', prefix='', baseline='persistence', sided='one-sided')
PROTOCOLS = (FORECAST,)


def reachable_d(protocol: Protocol = FORECAST) -> tuple[int, ...]:
    """The ``d`` bins the forecast populates: d = 1..PREDICTION_PATCHES, one patch each."""
    if protocol is not FORECAST:
        raise ValueError(f"unknown protocol {protocol!r}")
    return tuple(range(1, PREDICTION_PATCHES + 1))


def column(protocol: Protocol, base: str, d: int | None = None) -> str:
    """Column name for ``base``: the forecast keeps the existing name and takes no d suffix,
    since its reported horizons already are the d bins."""
    if protocol is not FORECAST:
        raise ValueError(f"unknown protocol {protocol!r}")
    if d is not None:
        raise ValueError(
            f"the forecast protocol carries the existing column names and "
            f"takes no d suffix: its reported horizons already ARE the d "
            f"bins (metrics.core.run_eval.horizon_d_patches). Asked for "
            f"'{base}' at d={d}."
        )
    return base


def horizon_d() -> np.ndarray:
    """``(PREDICTION_PATCHES,)`` int64 — the ``d`` of each horizon patch, in patch order."""
    return np.arange(1, PREDICTION_PATCHES + 1, dtype=np.int64)


def persistence_baseline(anchor_bg: float, n_steps: int) -> np.ndarray:
    """FORECAST's baseline: the last observed reading held flat."""
    return np.full(int(n_steps), float(anchor_bg), dtype=np.float64)


# Eligibility is PINNED to 24h, not MAX_CONTEXT_PATCHES — else a wider context re-selects the cohort
ELIGIBILITY_HOURS = 24.0
ELIGIBILITY_CONTEXT_PATCHES = int(round(ELIGIBILITY_HOURS * _PATCHES_PER_HOUR))
ELIGIBILITY_STEPS = (ELIGIBILITY_CONTEXT_PATCHES + PREDICTION_PATCHES) * PATCH_SIZE


def usable_steps(n_steps: int) -> int:
    """Whole patches of a segment, in steps — the length the window loops use."""
    return (int(n_steps) // PATCH_SIZE) * PATCH_SIZE


def _window_count(n: int, footprint: int, stride: int) -> int:
    return 0 if n < footprint else 1 + (n - footprint) // stride


@dataclass(frozen=True)
class CohortCensus:
    """Kept and dropped segment / window counts for one cohort at one ``n_ctx``."""
    cohort: str
    n_ctx: int
    stride_patches: int
    n_segments: int
    kept_segments: int
    ineligible_segments: int          # shorter than the PINNED 24 h footprint
    lost_to_context_segments: int     # eligible at the pin, unservable at n_ctx
    pinned_windows: int               # windows of the FIXED set
    kept_windows: int                 # windows this arm can actually serve
    lost_to_context_windows: int

    @property
    def dropped_segments(self) -> int:
        return self.ineligible_segments + self.lost_to_context_segments

    @property
    def dropped_windows(self) -> int:
        return self.pinned_windows - self.kept_windows

    def format(self) -> str:
        hrs = self.n_ctx / _PATCHES_PER_HOUR
        return (
            f"  [{self.cohort}] n_ctx={self.n_ctx} patches ({hrs:.1f} h), "
            f"stride {self.stride_patches} patches\n"
            f"    segments kept {self.kept_segments} / {self.n_segments}  "
            f"dropped {self.dropped_segments} "
            f"({self.ineligible_segments} shorter than the pinned "
            f"{ELIGIBILITY_HOURS:.0f} h footprint, "
            f"{self.lost_to_context_segments} lost to n_ctx)\n"
            f"    windows  kept {self.kept_windows} / {self.pinned_windows} "
            f"pinned  dropped {self.dropped_windows} "
            f"({self.lost_to_context_windows} lost to n_ctx)"
        )


def census_segments(cohort: str, segment_steps: Iterable[int], n_ctx: int,
                    stride_patches: int = 8) -> CohortCensus:
    """Kept and dropped segments and windows for one cohort. Eligibility is the pinned 24h
    footprint, so the window set is fixed across ``n_ctx``; what a wider ``n_ctx`` can't serve
    is reported as lost to ``n_ctx``, never dropped silently."""
    stride = int(stride_patches) * PATCH_SIZE
    run_footprint = (int(n_ctx) + PREDICTION_PATCHES) * PATCH_SIZE
    n_seg = kept = ineligible = lost_seg = 0
    pinned_w = kept_w = 0
    for raw in segment_steps:
        n_seg += 1
        n = usable_steps(raw)
        if n < ELIGIBILITY_STEPS:
            ineligible += 1
            continue
        pinned_w += _window_count(n, ELIGIBILITY_STEPS, stride)
        if n < run_footprint:
            lost_seg += 1
            continue
        kept += 1
        kept_w += _window_count(n, max(run_footprint, ELIGIBILITY_STEPS), stride)
    return CohortCensus(
        cohort=cohort, n_ctx=int(n_ctx), stride_patches=int(stride_patches),
        n_segments=n_seg, kept_segments=kept, ineligible_segments=ineligible,
        lost_to_context_segments=lost_seg, pinned_windows=pinned_w,
        kept_windows=kept_w, lost_to_context_windows=pinned_w - kept_w)


def context_note(n_ctx: int) -> str:
    """One line naming the evaluated context width against the trained mixture: headline numbers
    are measured at ``MAX_CONTEXT_PATCHES``, one width of the uniformly-sampled training mixture."""
    widths = MAX_CONTEXT_PATCHES - MIN_CONTEXT_PATCHES + 1
    mean_p = (MAX_CONTEXT_PATCHES + MIN_CONTEXT_PATCHES) / 2.0
    return (
        f"  n_ctx = {int(n_ctx)} patches ({int(n_ctx) / _PATCHES_PER_HOUR:.1f} h); "
        f"training draws n_ctx ~ U{{{MIN_CONTEXT_PATCHES}..{MAX_CONTEXT_PATCHES}}}, "
        f"mean {mean_p:.1f} patches ({mean_p / _PATCHES_PER_HOUR:.1f} h) — this "
        f"width is 1 of {widths} sampled widths"
    )


@dataclass
class RunReport:
    """Everything an evaluation must print: n_ctx, the forecast window count, the census."""
    label: str
    n_ctx: int
    n_windows: int = 0
    _census: list[CohortCensus] = field(default_factory=list)

    def observe(self, n: int = 1) -> None:
        """Record ``n`` scored forecast windows; each fills every d bin exactly once."""
        self.n_windows += int(n)

    def census(self, cohort: str, segment_steps: Iterable[int],
               stride_patches: int = 8) -> CohortCensus:
        c = census_segments(cohort, segment_steps, self.n_ctx, stride_patches)
        self._census.append(c)
        return c

    def format(self) -> str:
        lines = [f"=== PROTOCOL REPORT · {self.label} ===", context_note(self.n_ctx)]
        for c in self._census:
            lines.append(c.format())
        lines.append(f"  forecast windows scored: {self.n_windows} "
                     f"(one patch at each d in {reachable_d()})")
        return "\n".join(lines)

    def emit(self) -> None:
        print(self.format(), flush=True)


def main() -> None:
    """Self-report: the forecast protocol's d axis and the thresholds."""
    print(f"  forecast: reachable d {reachable_d()}, baseline {FORECAST.baseline}, "
          f"columns = the existing names")
    print("  thresholds:", "UNSET" if not THRESHOLDS else THRESHOLDS)


if __name__ == '__main__':
    main()

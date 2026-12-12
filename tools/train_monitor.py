#!/usr/bin/env python3
import argparse
import csv
import json
import math
import re
import time
from pathlib import Path

import plotext as plt
from rich.console import Console, ConsoleOptions
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

ROOT = Path(__file__).resolve().parent.parent
PALETTE = ("cyan", "magenta", "green", "yellow", "red", "blue", "white")
WAIT_LOG = "waiting for the first log line"
WAIT_VAL = "waiting for the first validation"

# Series are header regexes so horizons and zones follow the trainer. (title, [rx], hint, ref)
RUNS = {
    "train": {
        "dir": ROOT / "logs",
        "files": ("training_log.csv", "validation_log.csv"),
        "charts": [
            ("Loss  (lower is better)",
             [r"loss_total", r"loss_ema", r"val_loss_total(_\d+h)?"], WAIT_LOG, None),
            ("Loss terms", [r"loss_Q", r"loss_D", r"loss_tod"], WAIT_LOG, None),
            ("BG RMSE, held-out  (mg/dL)", [r"bg_rmse_\d+"], WAIT_VAL, None),
            ("90% band coverage, held-out  (target 0.90)", [r"coverage90@\d+"], WAIT_VAL, 0.9),
            ("Hypo detection, held-out", [r"hypo_recall", r"hypo_precision"], WAIT_VAL, None),
            ("DTS error grid zones, held-out  (%)", [r"dts_[a-z]+_pct"], WAIT_VAL, None),
        ],
    },
    "finetune": {
        "dir": ROOT / "checkpoints_finetune",
        "files": ("finetune_log.csv",),
        "charts": [
            ("Train loss at validation", [r"loss"], WAIT_VAL, None),
            ("DTS zone A share  (higher is better)", [r"mean_dts_a", r"dts_a_\d+"], WAIT_VAL, None),
            ("RMSE  (mg/dL)", [r"rmse_\d+"], WAIT_VAL, None),
            ("Band coverage", [r"band_cov_\d+"], WAIT_VAL, None),
        ],
    },
}


class CsvLog:
    """Follows a CSV as it grows; a restart that rewinds the step drops the newer history."""

    def __init__(self, path: Path):
        self.path = path
        self.reset()

    def reset(self):
        self.pos, self.buf = 0, ""
        self.header: list[str] | None = None
        self.series: dict[str, tuple[list[float], list[float]]] = {}
        self.last: dict[str, float] = {}
        self.changed: float | None = None

    def poll(self):
        try:
            st = self.path.stat()
        except FileNotFoundError:
            return
        if st.st_size < self.pos:
            self.reset()
        if st.st_size == self.pos:
            return
        with open(self.path, newline="") as f:
            f.seek(self.pos)
            self.buf += f.read()
            self.pos = f.tell()
        self.changed = st.st_mtime
        *lines, self.buf = self.buf.split("\n")
        for row in csv.reader(lines):
            if not row:
                continue
            if self.header is None:
                self.header = row
            else:
                self.add(dict(zip(self.header, row)))

    def add(self, rec: dict[str, str]):
        try:
            step = float(rec.pop("step"))
        except (KeyError, ValueError):
            return
        self.last = {"step": step}
        for k, s in rec.items():
            try:
                v = float(s)
            except ValueError:
                continue
            if not math.isfinite(v):
                continue
            self.last[k] = v
            xs, ys = self.series.setdefault(k, ([], []))
            while xs and xs[-1] >= step:
                xs.pop()
                ys.pop()
            xs.append(step)
            ys.append(v)


class Monitor:
    def __init__(self, logs: list[CsvLog]):
        self.logs = logs

    def poll(self):
        for log in self.logs:
            log.poll()

    def keys(self, pattern: str) -> list[str]:
        rx = re.compile(pattern)
        ks = [k for log in self.logs for k in (log.header or ())
              if k != "step" and rx.fullmatch(k)]
        # A long-horizon run plots the selected whole-horizon loss, not its 2 h slice.
        if any(re.fullmatch(r"val_loss_total_\d+h", k) for k in ks):
            ks = [k for k in ks if k != "val_loss_total"]
        return ks

    def series(self, key: str):
        for log in self.logs:
            if key in log.series:
                return log.series[key]
        return None


def plot(series: list, width: int, height: int, first_step: float, ref: float | None) -> str:
    plt.clf()
    plt.limitsize(False, False)
    plt.plotsize(width, height)
    plt.theme("clear")
    for xs, ys, color in series:
        pts = [(x / 1000, y) for x, y in zip(xs, ys) if x >= first_step]
        if pts:
            # plotext calls ANSI colour 3 "orange"; an unknown name falls back to white.
            plt.plot(*zip(*pts), color={"yellow": "orange"}.get(color, color), marker="braille")
    if ref is not None:
        plt.hline(ref, "gray")
    plt.xlabel("k steps")
    return plt.build()


class Chart:
    def __init__(self, mon: Monitor, patterns: list, hint: str, ref, first_step: float):
        self.mon, self.hint, self.ref, self.first_step = mon, hint, ref, first_step
        keys = [k for p in patterns for k in mon.keys(p)]
        self.specs = [(k, PALETTE[i % len(PALETTE)]) for i, k in enumerate(keys)]

    def __rich_console__(self, console: Console, options: ConsoleOptions):
        legend = Text()
        for key, color in self.specs:
            if legend:
                legend.append("   ")
            legend.append("━━ ", style=color)
            legend.append(key, style=f"bold {color}")
        series = [(*s, c) for k, c in self.specs if (s := self.mon.series(k))]
        width, height = options.max_width, options.height or 14
        n_legend = len(legend.wrap(console, width)) if legend else 0
        if legend:
            yield legend
        if not series:
            yield Text(f"\n{self.hint}", style="dim italic")
            return
        yield Text.from_ansi(plot(series, width, max(height - n_legend, 5),
                                  self.first_step, self.ref))


def fmt_duration(s: float) -> str:
    h, rem = divmod(int(s), 3600)
    return f"{h}h {rem // 60:02d}m" if h else f"{rem // 60}m {rem % 60:02d}s"


def best(xs_ys, lower: bool):
    if not xs_ys or not xs_ys[1]:
        return None
    xs, ys = xs_ys
    i = (min if lower else max)(range(len(ys)), key=ys.__getitem__)
    return xs[i], ys[i]


def status(run: str, mon: Monitor, total_steps: int | None, stale_s: float) -> Table:
    t = Table.grid(padding=(0, 2))
    t.add_column(style="bold")
    t.add_column()
    t.add_column(style="dim")
    last = mon.logs[0].last
    val = mon.logs[-1].last
    step = int(last.get("step", 0))
    t.add_row("step", f"{step:,} / {total_steps:,}" if total_steps else f"{step:,}",
              "optimizer updates so far")
    times = (mon.series("step_time_seconds") or ([], []))[1][-10:]
    if times:
        sps = sum(times) / len(times)
        t.add_row("speed", f"{sps:.2f} s/step", "averaged over recent log lines")
        if total_steps:
            t.add_row("eta", fmt_duration(max(total_steps - step, 0) * sps),
                      f"time to step {total_steps:,} at this speed, validation excluded")
    if "lr_muon" in last:
        t.add_row("lr", f"muon {last['lr_muon']:.2e}   adam {last['lr_adam']:.2e}", "")
    if "grad_norm" in last:
        t.add_row("grad norm", f"{last['grad_norm']:.3f}", "before clipping")
    if "gpu_memory_mb" in last:
        t.add_row("gpu mem", f"{last['gpu_memory_mb']:,.0f} MB", "")
    if run == "train":
        sel = next((k for k in val if re.fullmatch(r"val_loss_total_\d+h", k)), "val_loss_total")
        if sel in val:
            t.add_row("last val", f"{val[sel]:.4f}   (step {int(val['step']):,})", sel)
        if b := best(mon.series(sel), lower=True):
            t.add_row("best val", f"{b[1]:.4f}   (step {int(b[0]):,})",
                      "checkpoint selection metric")
    elif "mean_dts_a" in val:
        t.add_row("last val", f"mean DTS A {val['mean_dts_a']:.4f}   (step {int(val['step']):,})",
                  "")
    changed = [c for log in mon.logs if (c := log.changed)]
    if changed:
        age = time.time() - max(changed)
        t.add_row("updated", Text(f"{fmt_duration(age)} ago", style="red" if age > stale_s else ""),
                  "red if the logs have gone quiet (training stopped?)")
    return t


def render(run: str, mon: Monitor, title: str, total_steps, last_n, stale_s) -> Layout:
    step = int(mon.logs[0].last.get("step", 0))
    first = max(0, step - last_n) if last_n else 0
    table = status(run, mon, total_steps, stale_s)
    charts = RUNS[run]["charts"]
    root = Layout()
    root.split_column(Layout(name="status", size=max(table.row_count, 1) + 2), Layout(name="charts"))
    root["status"].update(Panel(table, title=f"[bold]{title}", border_style="blue"))
    cells = [Layout() for _ in charts]
    rows = [Layout() for _ in range(0, len(cells), 2)]
    root["charts"].split_column(*rows)
    for i, row in enumerate(rows):
        row.split_row(*cells[2 * i:2 * i + 2])
    for cell, (name, patterns, hint, ref) in zip(cells, charts):
        cell.update(Panel(Chart(mon, patterns, hint, ref, first), title=f"[bold]{name}",
                          border_style="grey50"))
    return root


def main():
    ap = argparse.ArgumentParser(description="Live dashboard for a Polyphemus training run.")
    ap.add_argument("--run", default="train", choices=list(RUNS))
    ap.add_argument("--dir", type=Path, default=None,
                    help="log directory; default logs/ (train) or checkpoints_finetune/ (finetune)")
    ap.add_argument("--total-steps", type=int, default=None,
                    help="default: total_steps from <dir>/resolved_config.json, if present")
    ap.add_argument("--last", type=int, default=None, metavar="STEPS",
                    help="only plot the most recent STEPS steps")
    ap.add_argument("--interval", type=float, default=2.0, help="seconds between refreshes")
    ap.add_argument("--stale", type=float, default=600.0, metavar="SECONDS",
                    help="flag the logs as quiet after this long without a write")
    args = ap.parse_args()

    spec = RUNS[args.run]
    d = args.dir or spec["dir"]
    total = args.total_steps
    if total is None:
        try:
            total = json.loads((d / "resolved_config.json").read_text()).get("total_steps")
        except (FileNotFoundError, json.JSONDecodeError):
            pass
    mon = Monitor([CsvLog(d / f) for f in spec["files"]])

    def frame():
        return render(args.run, mon, str(d), total, args.last, args.stale)

    mon.poll()
    with Live(frame(), screen=True, auto_refresh=False) as live:
        try:
            while True:
                time.sleep(args.interval)
                mon.poll()
                live.update(frame(), refresh=True)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()

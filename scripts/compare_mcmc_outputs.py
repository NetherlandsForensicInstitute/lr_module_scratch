"""Compare the MCMC parameter traces of a full-models run.

Every `mcmc_output` folder of a run contains, per batch, the posterior samples of the
parameters of the fitted distributions (`batch_XX-<hypothesis>_<distribution>_<parameter>-values.csv`).
This script overlays those traces as KDE curves, so the cross-validation batches can be
compared with the full-fit posterior. One figure is created per mark type and parameter.

Run with `pdm run python scripts/compare_mcmc_outputs.py`; set `RUN` to inspect a
specific run instead of the latest one.
"""

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from KDEpy import FFTKDE
from matplotlib import pyplot as plt

DEFAULT_OUTPUT_ROOT = Path(__file__).resolve().parents[1] / "output"

# set to a run directory to inspect a specific run; `None` means the latest run in `output/`
RUN: Path | None = None

RUN_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}-\d{2}-\d{2}_")  # run names start with their timestamp
TRACE_PATTERN = re.compile(r"^batch_(\d+)-h(\d)_(.+)_(.+)-values\.csv$")

MARK_TYPES = ("breech_face_impression", "firing_pin_impression")
CV = "CV"
FULL_FIT = "full fit"

KDE_BANDWIDTH = "silverman"  # same bandwidth as the distribution plots lir writes
FULL_FIT_COLOR = "#c0392b"
CV_COLORS = plt.get_cmap("Blues")
INTERVAL = (0.05, 0.95)  # credible interval in the summary, matches the model config


@dataclass(frozen=True)
class Trace:
    """One MCMC parameter trace from a `*-values.csv` file."""

    source: str
    batch: int
    hypothesis: int
    distribution: str
    parameter: str
    values: np.ndarray

    @property
    def label(self) -> str:
        return FULL_FIT if self.source == FULL_FIT else f"CV batch {self.batch:02d}"


def find_latest_run(output_root: Path) -> Path:
    """Return the run directory with the most recent timestamp in its name."""
    runs = [path for path in output_root.iterdir() if path.is_dir() and RUN_PATTERN.match(path.name)]
    if not runs:
        raise SystemExit(f"no run directories found in {output_root}")
    return max(runs, key=lambda path: path.name)  # timestamps in the names sort chronologically


def read_traces(folder: Path, source: str) -> list[Trace]:
    """Read all parameter traces from one `mcmc_output` folder."""
    traces = []
    for path in sorted(folder.glob("*-values.csv")):
        match = TRACE_PATTERN.match(path.name)
        if match is not None:
            batch, hypothesis, distribution, parameter = match.groups()
            traces.append(Trace(source, int(batch), int(hypothesis), distribution, parameter, np.loadtxt(path)))
    return traces


def plot_parameter(mark_type: str, parameter: str, traces: list[Trace], output_dir: Path) -> Path:
    """Draw the overlaid KDE curves of one parameter and save the figure."""
    traces = sorted(traces, key=lambda trace: (trace.source == FULL_FIT, trace.batch))
    lower = min(float(trace.values.min()) for trace in traces)
    upper = max(float(trace.values.max()) for trace in traces)
    padding = 0.1 * (upper - lower) if upper > lower else 0.1
    grid = np.linspace(lower - padding, upper + padding, 2**10)
    cv_batches = [trace.batch for trace in traces if trace.source == CV]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for trace in traces:
        if trace.source == CV:
            color = CV_COLORS(np.linspace(0.45, 0.85, len(cv_batches))[cv_batches.index(trace.batch)])
            linewidth = 1.8
        else:
            color, linewidth = FULL_FIT_COLOR, 2.4
        density = FFTKDE(bw=KDE_BANDWIDTH).fit(trace.values).evaluate(grid)
        ax.plot(grid, density, color=color, linewidth=linewidth, label=trace.label)

    hypothesis, distribution = traces[0].hypothesis, traces[0].distribution
    ax.set_title(f"{mark_type.replace('_', ' ')}: {parameter} (H{hypothesis} {distribution})")
    ax.set_xlabel(parameter)
    ax.set_ylabel("probability density")
    ax.set_xlim(grid[0], grid[-1])
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()

    output_path = output_dir / f"{mark_type}_{parameter}.png"
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def main() -> None:
    """Write the comparison figures for the latest run."""
    run_dir = RUN or find_latest_run(DEFAULT_OUTPUT_ROOT)
    if not run_dir.is_dir():
        raise SystemExit(f"run directory not found: {run_dir}")

    output_dir = run_dir / "model_comparison_plots"
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"run: {run_dir}")

    for mark_type in MARK_TYPES:
        traces = read_traces(run_dir / mark_type / "mcmc_output", CV) + read_traces(
            run_dir / f"{mark_type}_full_fit" / "mcmc_output", FULL_FIT
        )
        if not traces:
            print(f"\nno mcmc_output traces found for {mark_type}, skipping")
            continue

        print(f"\n{mark_type}")
        for parameter in sorted({trace.parameter for trace in traces}):  # alpha, beta, p
            parameter_traces = [trace for trace in traces if trace.parameter == parameter]
            output_path = plot_parameter(mark_type, parameter, parameter_traces, output_dir)
            print(f"  {parameter} -> {output_path.name}")
            for trace in sorted(parameter_traces, key=lambda trace: (trace.source == FULL_FIT, trace.batch)):
                low, high = np.quantile(trace.values, INTERVAL)
                print(f"    {trace.label:<10} median {np.median(trace.values):8.4f}  [{low:8.4f}, {high:8.4f}]")


if __name__ == "__main__":
    main()

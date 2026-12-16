import csv
import logging
from collections import OrderedDict
from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path
from typing import IO, Any

from lir import LLRData
from lir.aggregation import Aggregation, AggregationData
from lir.config.base import ConfigAttribute, ConfigValue, check_is_empty, config_parser
from lir.config.metrics import parse_metrics
from lir.metrics import MetricType
from lir.util import check_not_none

LOG = logging.getLogger(__name__)


class WriteMetricsToCsvPerRun(Aggregation):
    """
    Write aggregated metrics to a CSV file inside each run's output directory.

    This behaves like lir's built-in `metrics` aggregation, but resolves the output path relative to the run output
    directory instead of the experiment output directory. This makes it suitable inside a `by_category` aggregation:
    each category gets its own `metrics.csv` in its category folder without overwriting the experiment-level
    `metrics.csv`.

    Parameters
    ----------
    path : Path | str
        Path to the CSV file, relative to each run's output directory.
    columns : Mapping[str, Callable]
        Mapping of column names to metric functions that compute the values for those columns.
    """

    def __init__(self, path: Path | str, columns: Mapping[str, Callable[[LLRData], Any]]):
        self.path = Path(path)
        self.columns = columns
        self._writers: dict[Path, tuple[IO[Any], csv.DictWriter]] = {}

    @staticmethod
    def _safe_call(fn: Callable[[], Any], message: str) -> Any:
        try:
            return fn()
        except Exception as e:
            LOG.warning(f"{message}: {e}")
            return ""

    def report(self, data: AggregationData) -> None:
        """
        Write one row of metrics to the CSV file for the current run.

        Parameters
        ----------
        data : AggregationData
            The aggregated data for which to compute and write the metrics.
        """
        columns = [
            (key, self._safe_call(partial(metric, check_not_none(data.llrdata)), f"calculating metric {key} failed"))
            for key, metric in self.columns.items()
        ]
        metrics: list[tuple[str, str]] = []
        for name, value in columns:
            if isinstance(value, (list, tuple)):
                for index, metric_value in enumerate(value):
                    metrics.append((f"{name}_{index}", str(metric_value)))
            else:
                metrics.append((name, str(value)))

        results = OrderedDict([(k, str(v)) for k, v in data.parameters.items()] + metrics)
        path = data.resolve_path_for_run(self.path)

        if path not in self._writers:
            path.parent.mkdir(parents=True, exist_ok=True)
            file = open(path, "w", newline="")  # noqa: SIM115
            writer = csv.DictWriter(file, fieldnames=results.keys())
            writer.writeheader()
            self._writers[path] = (file, writer)

        file, writer = self._writers[path]
        writer.writerow(results)
        file.flush()

    def close(self) -> None:
        """Close all open CSV files."""
        for file, _ in self._writers.values():
            file.close()
        self._writers.clear()


@config_parser(attributes=[ConfigAttribute("columns", list[MetricType], required=True)])
def metrics_csv(config: ConfigValue, output_dir: Path) -> WriteMetricsToCsvPerRun:
    """
    Parse a metrics CSV configuration that writes per run instead of per experiment.

    Parameters
    ----------
    config : ConfigValue
        The configuration dictionary for the metrics CSV.
    output_dir : Path
        The directory where the metrics CSV will be saved (unused, resolved per run).

    Returns
    -------
    WriteMetricsToCsvPerRun
        An instance configured to write metrics to a CSV file in each run output directory.
    """
    columns = parse_metrics(config.pop("columns", default=["cllr", "cllr_min"]), output_dir)
    check_is_empty(config)
    return WriteMetricsToCsvPerRun("metrics.csv", columns)

from pathlib import Path

import confidence
import pytest
from lir.main import initialize_experiments


MODELS_DIR = Path(__file__).parent.parent / "lrmodule" / "yamls"
MODEL_YAML_FILES = sorted(MODELS_DIR.rglob("*.yaml"))


@pytest.mark.parametrize(
    "yaml_file",
    MODEL_YAML_FILES,
    ids=lambda path: str(path.relative_to(MODELS_DIR)),
)
def test_model_yaml_has_valid_lir_syntax(yaml_file: Path, tmp_path: Path):
    """Check that a model YAML file can be parsed by the installed lir version.

    The experiment is only parsed, not run.
    """
    cfg = confidence.Configuration(confidence.loadf(yaml_file), {"output_path": str(tmp_path)})
    initialized = initialize_experiments(cfg)
    assert initialized.experiments

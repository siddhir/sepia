"""Every result records which benchmark protocol produced it.

A git commit identifies code, not whether two results are comparable: a
protocol change (augmentation order, adapter seeding, model selection,
the schedule) can move every number, while results from both sides sit
in the same (dataset, model) directories. `protocol_version` names the
protocol a run followed, so a consumer can refuse to average across it.
"""

import json

from sepia.logging import PROTOCOL_VERSION, BenchmarkLogger


def test_final_results_carry_the_protocol_version(tmp_path):
    logger = BenchmarkLogger(experiment_name="run", output_dir=tmp_path)

    logger.log_final_results({"dice": 0.5})

    written = json.loads(next(tmp_path.rglob("final_results.json")).read_text())
    assert written["provenance"]["protocol_version"] == PROTOCOL_VERSION


def test_provenance_names_the_numeric_stack_and_the_runtime(tmp_path):
    """Besides torch, timm and transformers, the packages that compute the
    metrics (numpy, scikit-learn, scipy) and the Python, CUDA and GPU a
    number came from are recorded.
    """
    import platform

    import numpy
    import scipy
    import sklearn

    logger = BenchmarkLogger(experiment_name="run", output_dir=tmp_path)
    logger.log_final_results({"dice": 0.5})
    provenance = json.loads(
        next(tmp_path.rglob("final_results.json")).read_text()
    )["provenance"]

    versions = provenance["package_versions"]
    assert versions["numpy"] == numpy.__version__
    assert versions["scikit-learn"] == sklearn.__version__
    assert versions["scipy"] == scipy.__version__
    runtime = provenance["runtime"]
    assert runtime["python"] == platform.python_version()
    assert set(runtime) >= {"python", "cuda", "cudnn", "gpu"}

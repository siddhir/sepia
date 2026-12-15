r"""Copy one run where `scripts/paired_bootstrap.py` reads it: the
committed-result wrapper and training curves under
`<results-root>/<dataset>/<model>/` (`docs/results_format.md`, "The committed
result"), and the run's prediction tables with their copy record under
`<predictions-root>/<dataset>/<model>/` (`scripts/predictions_record.py`).

    uv run --no-sync python scripts/copy_run.py \
        $OUTPUT_DIR/results/adel/<model>/cls/benchmark/<timestamp> \
        --dataset adel --model <model> --gpu-class h100

Replaces the pair's earlier copy. The defaults are the trees the bootstrap
and the page read, inside the checkout.
"""

from __future__ import annotations

import argparse
import json
import shutil

from scripts.predictions_record import COPY_RECORD_NAME, _sha256
from sepia.utils import REPO_ROOT, Path, committed_results_dir


def copy_run(
    run_dir: Path,
    dataset: str,
    model: str,
    results_root: Path,
    predictions_root: Path,
    gpu_class: str | None = None,
) -> None:
    run_dir = Path(run_dir).resolve()
    result = Path(results_root) / dataset / model
    result.mkdir(parents=True, exist_ok=True)
    wrapper = {
        "gpu_class": gpu_class,
        "metrics": json.loads((run_dir / "final_results.json").read_text()),
        "run_timestamp": run_dir.name,
        "source": "published",
        "source_run_dir": str(run_dir),
    }
    (result / "final_results.json").write_text(
        json.dumps(wrapper, indent=2) + "\n"
    )
    for name in ("train_metrics.csv", "val_metrics.csv"):
        if (run_dir / name).is_file():
            shutil.copy2(run_dir / name, result / name)

    predictions = Path(predictions_root) / dataset / model
    shutil.rmtree(predictions, ignore_errors=True)
    shutil.copytree(run_dir / "predictions", predictions)
    files = {
        p.name: {"sha256": _sha256(p), "size": p.stat().st_size}
        for p in sorted(predictions.iterdir())
    }
    record = {
        "files": files,
        "problems": [],
        "run_timestamp": run_dir.name,
        "source_run_dir": str(run_dir),
    }
    (predictions / COPY_RECORD_NAME).write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n"
    )
    print(f"{dataset}/{model}: {run_dir.name}, {len(files)} prediction files")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--gpu-class", help="a100, h100, gh200, ...")
    parser.add_argument(
        "--results-root", type=Path, default=committed_results_dir()
    )
    parser.add_argument(
        "--predictions-root",
        type=Path,
        default=REPO_ROOT / "results_predictions",
    )
    args = parser.parse_args(argv)
    copy_run(
        args.run_dir,
        args.dataset,
        args.model,
        args.results_root,
        args.predictions_root,
        args.gpu_class,
    )


if __name__ == "__main__":
    main()

"""Score robustness of adel's heads across TUM-HER2-TwoScans's two scanners.

The adel run scores every head on the same bags under both scanners
(`her2_scanner_gt450`, `her2_scanner_at2`: identical tiles, paired by
`sample_id`). This compares a head's two predictions per bag, without the
labels:

- `agreement_qwk`: quadratic-weighted kappa between the GT450 and AT2 scores;
- `flip_rate`: share of bags whose predicted score changes;
- `flip_rate_low_high`: share crossing between 0/1+ and 2+/3+;
- `flip_rate_3plus`: share moving into or out of 3+;
- `expected_score_shift`: mean of AT2 minus GT450 probability-weighted
  score (> 0: AT2 scores higher), and `abs_expected_score_shift`.

Each metric is the mean over heads; the interval resamples slides with all
their bags (2.5th and 97.5th percentiles of the head mean).

    uv run python -m scripts.robustness_eval.score_agreement --model h0_mini
"""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import typer
from loguru import logger

from sepia.analysis.units import unit_recipe
from sepia.logging import _capture_git_state
from sepia.utils import run_outputs_dir

app = typer.Typer(pretty_exceptions_enable=False)

PAIR = ("her2_scanner_gt450", "her2_scanner_at2")
NB_CLASSES = 4


def load_pairs(run_dir: Path) -> list[pd.DataFrame]:
    """One table per head: `sample_id`, `pred_a`, `pred_b`, `exp_a`, `exp_b`."""
    heads = []
    for path_a in sorted(
        (run_dir / "predictions").glob(f"test_{PAIR[0]}__*.parquet")
    ):
        suffix = path_a.name.removeprefix(f"test_{PAIR[0]}")
        path_b = path_a.with_name(f"test_{PAIR[1]}{suffix}")
        if not path_b.exists():
            raise FileNotFoundError(f"{path_b} is missing for {path_a.name}.")
        sides = []
        for tag, path in (("a", path_a), ("b", path_b)):
            df = pd.read_parquet(path)
            probs = df[[f"probs_{k}" for k in range(NB_CLASSES)]].to_numpy()
            sides.append(
                pd.DataFrame({
                    "sample_id": df["sample_id"],
                    f"pred_{tag}": df["preds"].to_numpy(),
                    f"exp_{tag}": probs @ np.arange(NB_CLASSES),
                })
            )
        pair = sides[0].merge(sides[1], on="sample_id", validate="one_to_one")
        if len(pair) != len(sides[0]) or len(pair) != len(sides[1]):
            raise ValueError(f"{suffix}: the two scanners' bags differ.")
        heads.append(pair)
    if not heads:
        raise FileNotFoundError(f"No {PAIR[0]} predictions under {run_dir}.")
    return heads


def _qwk(a: np.ndarray, b: np.ndarray, weights: np.ndarray) -> float:
    """Quadratic-weighted kappa of two score vectors, bags weighted."""
    k = NB_CLASSES
    observed = np.bincount(a * k + b, weights=weights, minlength=k * k).reshape(
        k, k
    )
    total = observed.sum()
    expected = np.outer(observed.sum(1), observed.sum(0)) / total
    w = (np.subtract.outer(np.arange(k), np.arange(k)) ** 2) / (k - 1) ** 2
    denominator = (w * expected).sum()
    return float(1 - (w * observed).sum() / denominator) if denominator else 1.0


def head_metrics(pair: pd.DataFrame, weights: np.ndarray) -> dict[str, float]:
    """The metrics of one head, each bag weighted by `weights`."""
    a, b = pair["pred_a"].to_numpy(), pair["pred_b"].to_numpy()
    shift = pair["exp_b"].to_numpy() - pair["exp_a"].to_numpy()

    def mean(x: np.ndarray) -> float:
        return float(np.average(x, weights=weights))

    return {
        "agreement_qwk": _qwk(a, b, weights),
        "flip_rate": mean(a != b),
        "flip_rate_low_high": mean((a >= 2) != (b >= 2)),
        "flip_rate_3plus": mean((a == 3) != (b == 3)),
        "expected_score_shift": mean(shift),
        "abs_expected_score_shift": mean(np.abs(shift)),
    }


def summarise(heads: list[pd.DataFrame], n_boot: int, seed: int = 0) -> dict:
    """Mean over heads of each metric, with a slide-bootstrap interval."""
    unit_of = unit_recipe(PAIR[0]).unit_of
    slides = heads[0]["sample_id"].map(unit_of)
    codes, uniques = pd.factorize(slides)
    for pair in heads[1:]:
        if not pair["sample_id"].equals(heads[0]["sample_id"]):
            raise ValueError("Heads were scored on different bags.")

    def head_mean(weights: np.ndarray) -> dict[str, float]:
        rows = [head_metrics(pair, weights) for pair in heads]
        return {m: float(np.mean([r[m] for r in rows])) for m in rows[0]}

    point = head_mean(np.ones(len(codes)))
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        # Each slide's bags count as often as the slide is drawn.
        counts = np.bincount(
            rng.integers(0, len(uniques), len(uniques)), minlength=len(uniques)
        )
        boots.append(head_mean(counts[codes].astype(float)))
    return {
        "metrics": {
            m: {
                "mean": point[m],
                "ci95": [
                    float(np.percentile([b[m] for b in boots], 2.5)),
                    float(np.percentile([b[m] for b in boots], 97.5)),
                ],
            }
            for m in point
        },
        "n_heads": len(heads),
        "n_bags": len(codes),
        "n_slides": len(uniques),
        "n_boot": n_boot,
    }


def latest_run(results_dir: Path, model: str) -> Path:
    """The model's newest adel run with the scanner pair's predictions."""
    runs = sorted(
        p.parent.parent
        for p in (results_dir / "adel" / model).glob(
            f"*/benchmark/*/predictions/test_{PAIR[0]}__*.parquet"
        )
    )
    if not runs:
        raise FileNotFoundError(f"No adel run of {model} under {results_dir}.")
    return runs[-1]


@app.command()
def main(
    model: Annotated[str, typer.Option(help="Model key.")],
    results_dir: Annotated[
        str | None,
        typer.Option(help="Run outputs. Defaults to $OUTPUT_DIR/results."),
    ] = None,
    run_dir: Annotated[
        str | None,
        typer.Option(help="An adel run directory. Defaults to the newest."),
    ] = None,
    n_boot: Annotated[int, typer.Option()] = 1000,
    output_path: Annotated[
        str | None,
        typer.Option(
            help="Defaults to data/out/results/her2_scanner_tiles/"
            "score_agreement_{model}.json."
        ),
    ] = None,
):
    run = Path(
        run_dir or latest_run(Path(results_dir or run_outputs_dir()), model)
    )
    summary = summarise(load_pairs(run), n_boot)
    summary["provenance"] = {
        **_capture_git_state(),
        "model_name": model,
        "run_dir": str(run),
        "written_at": datetime.now(timezone.utc).isoformat(),
    }
    output = Path(
        output_path
        or f"data/out/results/her2_scanner_tiles/score_agreement_{model}.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2))
    m = summary["metrics"]
    logger.info(
        f"{model}: agreement QWK {m['agreement_qwk']['mean']:.3f}, flip rate "
        f"{m['flip_rate']['mean']:.3f}, expected-score shift "
        f"{m['expected_score_shift']['mean']:+.3f} -> {output}"
    )


if __name__ == "__main__":
    app()

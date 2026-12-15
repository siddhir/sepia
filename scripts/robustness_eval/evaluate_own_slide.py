"""Own-slide cross-scanner retrieval on the TUM-HER2-TwoScans tile set.

Every tile of a slide is a query, once per scanner; its true match is the
same tile under the other scanner, and the pool is every tile of the same
slide: under the other scanner only (`cross`), or under both scanners,
leave-one-out (`global`). Neighbouring tiles are always in the pool. Each
view reports Recall@K and MRR as the mean over slides (the headline, each
slide counting once) and pooled over all queries. Per-slide values are
written to ``<output stem>.slides.parquet``.

Embeddings are cached one ``.npy`` per slide (float16, parquet row order)
under ``--embeddings-dir`` beside a ``fingerprint.json``; a rerun resumes,
and a cache made by another pipeline is refused.

    uv run python -m scripts.robustness_eval.evaluate_own_slide \
        --dataset-dir $OUTPUT_DIR/datasets/her2_scanner_tiles --model-name h0_mini
"""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated

from dotenv import load_dotenv

# huggingface_hub freezes cache paths at import time.
load_dotenv()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402
import typer  # noqa: E402
from loguru import logger  # noqa: E402
from tqdm import tqdm  # noqa: E402

from leaderboard.datasets.her2_scanner.tile_cache import (  # noqa: E402
    CACHE_NAME,
    cache_fingerprint,
    embed_slides,
)
from scripts.robustness_eval.model_loading import (  # noqa: E402
    resolve_her2_model_config,
)
from scripts.robustness_eval.provenance import her2_provenance  # noqa: E402
from sepia.logging import _sha256_file  # noqa: E402
from sepia.utils import resolve_output_dir  # noqa: E402

app = typer.Typer(pretty_exceptions_enable=False)

#: The cutoffs reported for every view.
KS = (1, 5, 10)
VIEWS = ("cross", "global")
#: Queries scored per similarity block.
BLOCK = 2048


def own_slide_ranks(
    embeddings: torch.Tensor, is_scan2: np.ndarray, partner: np.ndarray
) -> dict[str, np.ndarray]:
    """Rank of each tile's true match among its slide's tiles, per view.

    `embeddings` (n, d) are one slide's tiles, `is_scan2` (n,) marks the
    rows of `scan2`, `partner[i]` is the row of tile i under the other
    scanner. Ties count against the query.
    """
    device = embeddings.device
    emb = torch.nn.functional.normalize(embeddings.float(), dim=1)
    is_b = torch.as_tensor(is_scan2, device=device)
    target = torch.as_tensor(partner, device=device)
    ranks: dict[str, list[torch.Tensor]] = {view: [] for view in VIEWS}
    for start in range(0, len(emb), BLOCK):
        query = torch.arange(start, min(start + BLOCK, len(emb)), device=device)
        sim = emb[query] @ emb.T
        sim[torch.arange(len(query), device=device), query] = -torch.inf
        true = sim.gather(1, target[query, None])
        same_scanner = is_b[None, :] == is_b[query, None]
        beaten = sim >= true
        beaten.scatter_(1, target[query, None], False)
        ranks["global"].append(1 + beaten.sum(1))
        ranks["cross"].append(1 + (beaten & ~same_scanner).sum(1))
    return {view: torch.cat(r).cpu().numpy() for view, r in ranks.items()}


def view_metrics(
    ranks: np.ndarray, slides: np.ndarray
) -> tuple[dict, pd.DataFrame]:
    """Recall@K and MRR, mean over slides and pooled; the per-slide table."""
    table = pd.DataFrame(
        {f"recall@{k}": ranks <= k for k in KS} | {"mrr": 1 / ranks}
    ).assign(slide_id=slides)
    per_slide = table.groupby("slide_id").mean()
    per_slide["n_queries"] = table.groupby("slide_id").size()
    metrics = {
        f"{m}": float(per_slide[m].mean())
        for m in per_slide
        if m != "n_queries"
    }
    metrics |= {
        f"{m}_pooled": float(table[m].mean()) for m in table if m != "slide_id"
    }
    metrics |= {"n_slides": len(per_slide), "n_queries": len(table)}
    return metrics, per_slide


def score_slides(paths: list[Path], embeddings_dir: Path) -> dict[str, tuple]:
    """Own-slide ranks for every view, scored on the GPU when there is one."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ranks: dict[str, list[np.ndarray]] = {view: [] for view in VIEWS}
    slides = []
    for path in tqdm(paths, desc="Scoring"):
        rows = pq.read_table(path, columns=["tile_id", "scan"]).to_pandas()
        emb = torch.from_numpy(np.load(embeddings_dir / f"{path.stem}.npy")).to(
            device
        )
        if len(emb) != len(rows):
            raise RuntimeError(
                f"{path.stem}: {len(emb)} embeddings, {len(rows)} tiles."
            )
        is_scan2 = (rows["scan"] == "scan2").to_numpy()
        key = rows["tile_id"].to_numpy()
        order = {
            (b, t): i
            for i, (b, t) in enumerate(zip(is_scan2, key, strict=True))
        }
        partner = np.array([
            order[(not b, t)] for b, t in zip(is_scan2, key, strict=True)
        ])
        for view, r in own_slide_ranks(emb, is_scan2, partner).items():
            ranks[view].append(r)
        slides.append(np.full(len(rows), path.stem))
    slide_ids = np.concatenate(slides)
    return {
        view: view_metrics(np.concatenate(r), slide_ids)
        for view, r in ranks.items()
    }


@app.command()
def main(
    dataset_dir: Annotated[
        str, typer.Option(help="Directory with the tile set's slide parquets.")
    ],
    model_name: Annotated[
        str,
        typer.Option(
            help="Model name, matching leaderboard/models/<model_name>/."
        ),
    ],
    model_config: Annotated[
        str | None,
        typer.Option(
            help="Leaderboard model YAML config. Defaults to "
            "leaderboard/configs/models/{model_name}_client.yaml."
        ),
    ] = None,
    embeddings_dir: Annotated[
        str | None,
        typer.Option(
            help="Embedding cache. Defaults to "
            "$OUTPUT_DIR/features/her2_scanner_tiles/{model_name}."
        ),
    ] = None,
    batch_size: Annotated[int, typer.Option()] = 256,
    num_workers: Annotated[int, typer.Option()] = 16,
    output_path: Annotated[
        str | None,
        typer.Option(
            help="Metrics JSON. Defaults to data/out/results/"
            "her2_scanner_tiles/retrieval_metrics_{model_name}.json."
        ),
    ] = None,
):
    model_config = (
        model_config or f"leaderboard/configs/models/{model_name}_client.yaml"
    )
    config_model = resolve_her2_model_config(model_name, model_config)
    provenance = her2_provenance(dataset_dir, model_name)
    paths = sorted(Path(dataset_dir).glob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No parquet files found in {dataset_dir}.")
    cache = Path(
        embeddings_dir
        or resolve_output_dir() / "features" / CACHE_NAME / model_name
    )
    fingerprint = cache_fingerprint(
        model_name, model_config, paths, config_model
    )
    embed_slides(
        paths,
        cache,
        model_name,
        model_config,
        batch_size,
        num_workers,
        config_model=config_model,
    )
    scored = score_slides(paths, cache)

    output = Path(
        output_path
        or f"data/out/results/her2_scanner_tiles/retrieval_metrics_{model_name}.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    slides_path = output.with_suffix(".slides.parquet")
    pd.concat(
        {view: per_slide for view, (_, per_slide) in scored.items()},
        names=["view"],
    ).reset_index().to_parquet(slides_path, index=False)
    results = {view: metrics for view, (metrics, _) in scored.items()}
    results["provenance"] = {
        **provenance,
        "embeddings_fingerprint": fingerprint
        | {"slides": len(fingerprint["slides"])},
        "slides_file": {
            "file": slides_path.name,
            "sha256": _sha256_file(slides_path),
        },
        "written_at": datetime.now(timezone.utc).isoformat(),
    }
    output.write_text(json.dumps(results, indent=2))
    logger.info(
        f"cross recall@1 {results['cross']['recall@1']:.3f}, global recall@1 "
        f"{results['global']['recall@1']:.3f} (mean over slides) -> {output}"
    )


if __name__ == "__main__":
    app()

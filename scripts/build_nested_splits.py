"""Build five-fold nested, stratified slide manifests for COHORTS.

The slides are the sorted union of each cohort's fixed train/test IDs,
so no slide enters or leaves the benchmark. Labels are each per-slide Hub parquet's first-row
label column, matching the download commands' metadata.csv construction:
her2_score 0–3 (ADEL), pcr (IMPRESS), clinical TPS buckets 0 / 1-49 / 50-100 (MSK).
Each outer fold is test once; its other four rotate as validation.
HANCOCK keeps its official partition.
"""

import json
from collections import Counter
from dataclasses import dataclass
from typing import Annotated

import pyarrow.parquet as pq
import typer
from loguru import logger

from sepia.splitters.nested import NestedKFoldSplitter
from sepia.utils import Path

app = typer.Typer(add_completion=False)

ROOT = Path(__file__).resolve().parents[1]
NB_FOLDS = 5
SEED = 42


def _tps_bucket(tps: float) -> str:
    """The msk_lung_pdl1 stratum: `pd.cut(tps, bins=[-1, 0, 49, 101])`."""
    if tps <= 0:
        return "0"
    if tps <= 49:
        return "1-49"
    return "50-100"


@dataclass(frozen=True)
class Cohort:
    """Where a cohort's labels and manifests live."""

    repo_id: str
    label_column: str
    previous_manifest: str
    nested_manifest: str
    dataset: str
    stratify_col: str

    def stratum(self, label: object) -> str:
        if self.label_column == "tps":
            return _tps_bucket(float(label))  # type: ignore[arg-type]
        return str(label)


COHORTS = {
    "adel": Cohort(
        repo_id="wearewaiv/adel-her2",
        label_column="her2_score",
        previous_manifest="data/in/adel/splits.json",
        nested_manifest="data/in/adel/splits_nested.json",
        dataset="ADEL",
        stratify_col="her2_score",
    ),
    "impress_her2_pcr": Cohort(
        repo_id="wearewaiv/impress_her2",
        label_column="pcr",
        previous_manifest="data/in/impress_her2/splits_pcr.json",
        nested_manifest="data/in/impress_her2/splits_pcr_nested.json",
        dataset="IMPRESS HER2",
        stratify_col="pcr",
    ),
    "msk_lung_pdl1": Cohort(
        repo_id="wearewaiv/msk_lung_pdl1",
        label_column="tps",
        previous_manifest="data/in/msk_lung_pdl1/splits.json",
        nested_manifest="data/in/msk_lung_pdl1/splits_nested.json",
        dataset="MSK Lung PDL1",
        stratify_col="tps_bucket",
    ),
}


def cohort_ids(previous_manifest: dict) -> list[str]:
    """Every slide the previous manifest benchmarks, sorted."""
    fixed = previous_manifest["fixed_splits"]
    return sorted(set(fixed["train"]) | set(fixed["test"]))


def build_manifest(cohort: Cohort, strata: dict[str, str]) -> dict:
    """Build nested folds from sample-ID strata, with per-outer-test stratum counts."""
    samples = [
        {"sample_id": sample_id, "label": stratum}
        for sample_id, stratum in sorted(strata.items())
    ]
    splitter = NestedKFoldSplitter(
        nb_folds=NB_FOLDS, patient_aware=False, stratify=True, seed=SEED
    )
    manifest = splitter.split(samples)
    outer_tests = {
        fold["outer_fold"]: fold["test"]
        for fold in manifest["k_folds"]["folds"]
    }
    manifest["metadata"] = {
        "splitter": "NestedKFoldSplitter",
        "split_level": "slide",
        "patient_aware": False,
        "stratify": True,
        "stratify_col": cohort.stratify_col,
        "nb_folds": NB_FOLDS,
        "seed": SEED,
        "dataset": cohort.dataset,
        "n_slides": len(samples),
        "cohort_from": cohort.previous_manifest,
        "labels_from": f"{cohort.repo_id} ({cohort.label_column})",
        "test_strata_per_outer_fold": {
            str(outer): dict(sorted(Counter(strata[s] for s in ids).items()))
            for outer, ids in sorted(outer_tests.items())
        },
    }
    return manifest


def _read_strata(cohort: Cohort, sample_ids: list[str]) -> dict[str, str]:
    """Each slide's stratum, from its parquet's first row on the Hub."""
    from huggingface_hub import HfFileSystem
    from tqdm import tqdm

    fs = HfFileSystem()
    strata = {}
    for sample_id in tqdm(sample_ids, desc=cohort.repo_id):
        path = f"datasets/{cohort.repo_id}/data/{sample_id}.parquet"
        with fs.open(path, "rb") as f:
            first = (
                pq.ParquetFile(f)
                .read_row_group(0, columns=["slide_id", cohort.label_column])
                .slice(0, 1)
                .to_pydict()
            )
        if str(first["slide_id"][0]) != sample_id:
            raise ValueError(
                f"{path} holds slide {first['slide_id'][0]!r}, not "
                f"{sample_id!r}."
            )
        strata[sample_id] = cohort.stratum(first[cohort.label_column][0])
    return strata


@app.command()
def main(
    names: Annotated[
        list[str], typer.Argument(help=f"Cohorts, from {sorted(COHORTS)}.")
    ],
):
    """Write the nested manifest of each named cohort into data/in/."""
    for name in names:
        cohort = COHORTS[name]
        previous = json.loads((ROOT / cohort.previous_manifest).read_text())
        strata = _read_strata(cohort, cohort_ids(previous))
        manifest = build_manifest(cohort, strata)

        destination = ROOT / cohort.nested_manifest
        with open(destination, "w") as f:  # type: ignore[call-overload]
            json.dump(manifest, f, indent=2)
            f.write("\n")
        logger.info(
            f"{name}: {len(strata)} slides, "
            f"{len(manifest['k_folds']['folds'])} folds -> {destination}. "
            f"Test strata per outer fold: "
            f"{manifest['metadata']['test_strata_per_outer_fold']}"
        )


if __name__ == "__main__":
    app()

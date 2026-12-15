"""Download specs for the registered datasets and their external test sets.

Keep coverage aligned with `leaderboard.registry.DATASETS` and master.yaml:
omitted downloads otherwise fail only when an offline benchmark tries to read
them.
"""

from __future__ import annotations

import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from scripts.hub_revisions import (
    HUB_DATASET_REVISIONS,
    compare_flat_download,
    hub_file_digests,
    record_revision,
    recorded_revision,
    same_revision,
    summarise,
)

# Re-exported: callers and tests read the record's name from here.
from scripts.hub_revisions import REVISION_FILE as REVISION_FILE

# Limit child BLAS threads to avoid oversubscription across concurrent downloads.
# Preserve thread limits explicitly supplied by the caller.
_THREAD_LIMIT_ENV_VARS = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


@dataclass(frozen=True)
class DatasetSpec:
    """One dataset's download command and expected local layout."""

    name: str
    module_args: list[str]
    output_dir: str
    manifest_path: str | None
    # One download may feed several configs, each requiring !output <output_dir>.
    config_names: tuple[str, ...] = ()
    # Repo-relative overrides when shared parquets need distinct split manifests.
    # Unlisted configs use manifest_path (e.g. FTU competition vs IHC-only split).
    manifest_path_by_config: tuple[tuple[str, str], ...] = ()
    # Passed as --repo-id/--revision and checked against _hf_revision.txt.
    # None for off-Hub cohorts.
    repo_id: str | None = None
    revision: str | None = None
    # parquet hashes flattened files; lysto_jpg compares JPEGs to pinned shards.
    layout: str = "parquet"
    # Off-Hub verification checks (relative glob, count), never content hashes.
    # MIHIC/HER2-IHC-40x verify archive md5 at download.
    split_counts: tuple[tuple[str, int], ...] = ()


def _spec(
    name: str,
    module: str,
    *,
    subcommand: str | None = None,
    repo_id: str | None = None,
    manifest: bool | str = False,
    extra_args: tuple[str, ...] = (),
    configs: tuple[str, ...] = (),
    manifest_by_config: dict[str, str] | None = None,
    layout: str = "parquet",
    split_counts: dict[str, int] | None = None,
) -> DatasetSpec:
    # Resolve OUTPUT_DIR at download time, after .env has been loaded.
    output_dir = f"datasets/{name}"
    args = ["-m", module]
    if subcommand:
        args.append(subcommand)
    revision = None
    if repo_id:
        revision = HUB_DATASET_REVISIONS[repo_id]
        args += ["--repo-id", repo_id, "--revision", revision]
    args += list(extra_args)
    # True selects splits.json; a string selects another file in data/in/<name>.
    if manifest is True:
        manifest_path = f"data/in/{name}/splits.json"
    elif isinstance(manifest, str):
        manifest_path = f"data/in/{name}/{manifest}"
    else:
        manifest_path = None
    return DatasetSpec(
        name=name,
        module_args=args,
        output_dir=output_dir,
        manifest_path=manifest_path,
        config_names=configs or (name,),
        # Overrides use full repo-relative paths, potentially in another cohort.
        manifest_path_by_config=tuple(
            sorted((manifest_by_config or {}).items())
        ),
        repo_id=repo_id,
        revision=revision,
        layout=layout,
        split_counts=tuple((split_counts or {}).items()),
    )


DATASET_SPECS: list[DatasetSpec] = [
    # Off-Hub counts describe released folders before any validation carve.
    _spec(
        "mihic",
        "scripts.download.mihic",
        split_counts={
            "train/*/*.png": 195_001,
            "val/*/*.png": 49_260,
            "test/*/*.png": 65_437,
        },
    ),
    _spec(
        "her2_ihc_40x",
        "scripts.download.her2_ihc_40x",
        # Author WSI split, before the validation carve.
        split_counts={
            "train_data_wsi/*/*.png": 8_093,
            "test_data_wsi/*/*.png": 1_847,
        },
    ),
    _spec(
        "adel",
        "scripts.download.adel",
        subcommand="download",
        repo_id="wearewaiv/adel-her2",
        # Nested CV; splits.json, a fixed-test manifest, is not read.
        manifest="splits_nested.json",
    ),
    _spec(
        "cish",
        "scripts.download.cish",
        subcommand="download",
        repo_id="wearewaiv/cish",
        manifest=True,
    ),
    _spec(
        "her2match",
        "scripts.download.her2match",
        subcommand="download",
        repo_id="wearewaiv/her2match",
        manifest=True,
    ),
    _spec(
        "her2_scanner_tiles",
        "scripts.download.her2_scanner_tiles",
        subcommand="download",
        repo_id="SchuefflerLab/tum-her2-twoscans",
        configs=("her2_scanner_gt450", "her2_scanner_at2"),
        split_counts={"*.parquet": 200},
    ),
    _spec(
        "ftu_256_mpp1_nolung",
        "scripts.download.ftu",
        subcommand="download",
        repo_id="wearewaiv/ftu_256_mpp1_nolung",
        # The download keeps the Hub mirror's name; ftu_256_mpp1_hpa reads it.
        configs=("ftu_256_mpp1_hpa",),
        manifest_by_config={
            "ftu_256_mpp1_hpa": "data/in/ftu_256_mpp1_hpa/splits.json",
        },
    ),
    _spec(
        "lynsec_256_20X",
        "scripts.download.lynsec",
        subcommand="download",
        repo_id="wearewaiv/lynsec_256_20X",
        manifest=True,
    ),
    _spec(
        "deepliif_256_20X",
        "scripts.download.deepliif",
        subcommand="download",
        repo_id="wearewaiv/deepliif_256_20X",
        manifest=True,
    ),
    _spec(
        "deepliif_bc_256_20X",
        "scripts.download.deepliif",
        subcommand="download",
        repo_id="wearewaiv/deepliif_bc_256_20X",
        manifest=True,
    ),
    _spec(
        "lysto_256",
        "scripts.download.lysto",
        subcommand="download",
        repo_id="wearewaiv/lysto_256",
        layout="lysto_jpg",
    ),
    _spec(
        "msk_lung_pdl1",
        "scripts.download.msk_lung_pdl1",
        subcommand="download",
        repo_id="wearewaiv/msk_lung_pdl1",
        # Nested CV; splits.json, a fixed-test manifest, is not read.
        manifest="splits_nested.json",
    ),
    _spec(
        "hancock",
        "scripts.download.hancock",
        subcommand="download",
        repo_id="wearewaiv/hancock",
        manifest=True,
        # Shared tiles, separate dataset-keyed feature caches: budget both extractions.
        configs=("hancock",),
    ),
    _spec(
        "impress_her2",
        "scripts.download.impress_her2",
        subcommand="download",
        repo_id="wearewaiv/impress_her2",
        # pCR uses nested CV.
        manifest="splits_pcr_nested.json",
        configs=("impress_her2_pcr",),
    ),
    _spec(
        "endonuke",
        "scripts.download.endonuke",
        subcommand="download",
        repo_id="wearewaiv/endonuke",
        manifest=True,
    ),
    # RUMC download selects cohorts with --repo-id; --task belongs to preprocess.
    _spec(
        "rumc_pdl1",
        "scripts.download.rumc_pdl1",
        subcommand="download",
        repo_id="wearewaiv/rumc_pdl1",
        manifest=True,
    ),
    _spec(
        "rumc_nuclei",
        "scripts.download.rumc_pdl1",
        subcommand="download",
        # Required override: the command defaults to the PD-L1 mirror.
        repo_id="wearewaiv/rumc_nuclei",
        manifest=True,
    ),
    _spec(
        "pan_tumor_tlymph",
        "scripts.download.pan_tumor_tlymph",
        subcommand="download",
        repo_id="wearewaiv/pan_tumor_tlymph",
        manifest=True,
    ),
    _spec(
        "patherea",
        "scripts.download.patherea",
        subcommand="download",
        repo_id="wearewaiv/patherea",
        manifest=True,
    ),
    # The mirror has MYC/survival data too; only dlbcl_bcl2 reads it here.
    _spec(
        "dlbcl_morph_tma",
        "scripts.download.dlbcl_morph",
        subcommand="download",
        repo_id="wearewaiv/dlbcl_morph_tma",
        manifest="splits_nested_bcl2.json",
        configs=("dlbcl_bcl2",),
    ),
    # download-hf fetches tiles; download fetches raw data for preprocessing.
    _spec(
        "precise_256_20X",
        "scripts.download.precise",
        subcommand="download-hf",
        repo_id="wearewaiv/precise_256_20X",
        manifest=True,
    ),
]


@dataclass
class DownloadResult:
    """Outcome of attempting to download one dataset."""

    name: str
    status: str
    detail: str = ""


def is_downloaded(spec: DatasetSpec, output_dir_root) -> bool:
    """Return True if `spec`'s output directory exists and is non-empty."""
    output_path = output_dir_root / spec.output_dir
    return output_path.exists() and any(output_path.iterdir())


def _hub_api():
    from huggingface_hub import HfApi

    return HfApi()


def verify_download(spec: DatasetSpec, dataset_dir, hub_api) -> list[str]:
    """What differs between `dataset_dir` and `spec`'s mirror at its pin."""
    assert spec.repo_id is not None and spec.revision is not None
    if spec.layout == "lysto_jpg":
        from scripts.download.lysto import compare_extracted

        return compare_extracted(
            dataset_dir, hub_api, spec.repo_id, spec.revision
        )
    return compare_flat_download(
        dataset_dir, hub_file_digests(hub_api, spec.repo_id, spec.revision)
    )


def revision_mismatch(
    spec: DatasetSpec,
    output_dir_root,
    hub_api=None,
    rehash: bool = False,
    progress_fn=lambda msg: None,
) -> str | None:
    """Return why a download differs from its pin, or None.

    Reject another recorded revision. Hash an unrecorded download against
    the Hub and record only a full match; rehash also checks recorded pins.
    """
    if spec.revision is None:
        return None
    dataset_dir = Path(output_dir_root) / spec.output_dir
    recorded = recorded_revision(dataset_dir)
    if recorded is not None and not same_revision(recorded, spec.revision):
        return (
            f"{dataset_dir} holds revision {recorded}, pinned "
            f"{spec.revision}. Delete it and download again."
        )
    if same_revision(recorded, spec.revision) and not rehash:
        return None
    progress_fn(
        f"{spec.name}: hashing {dataset_dir} against "
        f"{spec.repo_id}@{spec.revision} ..."
    )
    try:
        problems = verify_download(
            spec, dataset_dir, hub_api if hub_api is not None else _hub_api()
        )
    except Exception as exc:  # noqa: BLE001 -- reported as the failure
        return (
            f"{dataset_dir} could not be verified against pinned "
            f"{spec.revision}: {type(exc).__name__}: {exc}"
        )
    if problems:
        return (
            f"{dataset_dir} does not match pinned {spec.revision}: "
            f"{summarise(problems)}. Delete it and download again."
        )
    if recorded is None:
        record_revision(dataset_dir, spec.revision)
    progress_fn(f"{spec.name}: matches {spec.revision}, recorded")
    return None


def _stream_and_log(cmd, cwd, log_path, progress_fn, dataset_name, **_):
    """Run cmd, teeing merged stdout/stderr to progress_fn and a durable log.

    Text-mode pipes treat tqdm carriage-return updates as separate lines.
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    for var in _THREAD_LIMIT_ENV_VARS:
        env.setdefault(var, "4")
    with (
        open(log_path, "w") as log_file,
        subprocess.Popen(
            cmd,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        ) as process,
    ):
        for line in process.stdout:
            log_file.write(line)
            progress_fn(f"{dataset_name}: {line.rstrip()}")
        process.wait()
    return subprocess.CompletedProcess(cmd, process.returncode)


def download_dataset(
    spec: DatasetSpec,
    repo_root,
    output_dir_root,
    run_fn=_stream_and_log,
    progress_fn=lambda msg: None,
    hub_api=None,
) -> DownloadResult:
    """Download one dataset, skipping an existing verified copy.

    repo_root is the subprocess cwd; data and logs/<name>.log live under
    output_dir_root, which can point outside the checkout.
    """
    dataset_dir = output_dir_root / spec.output_dir
    if is_downloaded(spec, output_dir_root):
        mismatch = revision_mismatch(
            spec, output_dir_root, hub_api=hub_api, progress_fn=progress_fn
        ) or count_mismatch(spec, output_dir_root)
        if mismatch:
            progress_fn(f"{spec.name}: {mismatch}")
            return DownloadResult(spec.name, "failed", mismatch)
        progress_fn(
            f"{spec.name}: already downloaded at {dataset_dir}, skipping"
        )
        return DownloadResult(
            spec.name,
            "skipped_existing",
            f"{dataset_dir} already populated",
        )

    log_path = Path(output_dir_root) / "logs" / f"{spec.name}.log"
    progress_fn(
        f"{spec.name}: downloading to {dataset_dir} ... (log: {log_path})"
    )
    result = run_fn(
        [
            "uv",
            "run",
            "--no-sync",
            "python",
            *spec.module_args,
            "--output-dir",
            str(dataset_dir),
        ],
        cwd=repo_root,
        log_path=log_path,
        progress_fn=progress_fn,
        dataset_name=spec.name,
    )
    if result.returncode != 0:
        progress_fn(f"{spec.name}: failed")
        detail = result.stderr[-2000:] if result.stderr else f"see {log_path}"
        return DownloadResult(spec.name, "failed", detail)
    # The download wrote the record, so this reads a file and hashes nothing.
    mismatch = revision_mismatch(spec, output_dir_root, hub_api=hub_api)
    if mismatch:
        progress_fn(f"{spec.name}: {mismatch}")
        return DownloadResult(spec.name, "failed", mismatch)
    progress_fn(f"{spec.name}: downloaded")
    return DownloadResult(spec.name, "downloaded")


def download_all(
    repo_root,
    output_dir_root,
    only: list[str] | None = None,
    run_fn=_stream_and_log,
    specs: list[DatasetSpec] | None = None,
    progress_fn=lambda msg: None,
    max_workers: int = 2,
    hub_api=None,
) -> list[DownloadResult]:
    """Download selected specs with up to max_workers subprocesses; output interleaves.

    Return one result per spec, recording exceptions as failures so other
    downloads continue. The caller decides whether failures abort setup.
    """
    specs = specs if specs is not None else DATASET_SPECS
    selected = [s for s in specs if only is None or s.name in only]
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(
                download_dataset,
                s,
                repo_root,
                output_dir_root,
                run_fn,
                progress_fn,
                hub_api,
            )
            for s in selected
        ]
        results = []
        for spec, future in zip(selected, futures, strict=True):
            try:
                results.append(future.result())
            except Exception as exc:  # noqa: BLE001 -- reported, not swallowed
                detail = f"{type(exc).__name__}: {exc}"
                progress_fn(f"{spec.name}: FAILED -- {detail}")
                results.append(DownloadResult(spec.name, "failed", detail))
        return results


def count_mismatch(spec: DatasetSpec, output_dir_root) -> str | None:
    """How `spec`'s download differs from its `split_counts`, or None."""
    dataset_dir = Path(output_dir_root) / spec.output_dir
    problems = []
    for pattern, expected in spec.split_counts:
        found = sum(1 for _ in dataset_dir.glob(pattern))
        if found != expected:
            problems.append(f"{pattern}: {found:,}, expected {expected:,}")
    if problems:
        return (
            f"{dataset_dir} does not hold the released images: "
            f"{summarise(problems)}. Delete it and download again."
        )
    return None


def registry_cohorts(
    specs: list[DatasetSpec] | None = None, master_config: dict | None = None
) -> set[str]:
    """Return specs read by the dataset registry and by their external test
    sets.

    A missing download of one of them fails verify-datasets, including under
    a wrong OUTPUT_DIR.
    """
    from leaderboard.registry import DATASETS

    specs = specs if specs is not None else DATASET_SPECS
    if master_config is None:
        import yaml

        from sepia.utils import CustomLoader

        master = (
            Path(__file__).resolve().parents[2]
            / "leaderboard"
            / "configs"
            / "master.yaml"
        )
        with open(master) as f:
            master_config = yaml.load(f, Loader=CustomLoader) or {}
    entries = set(DATASETS)
    needed = set(entries)
    for entry in entries:
        block = master_config.get(entry) or {}
        needed.update(block.get("external_test_dataset") or [])
    return {s.name for s in specs if needed & set(s.config_names)}


def verify_datasets(
    output_dir_root,
    only: list[str] | None = None,
    specs: list[DatasetSpec] | None = None,
    hub_api=None,
    rehash: bool = False,
    progress_fn=lambda msg: None,
) -> list[DownloadResult]:
    """Verify existing downloads without downloading; record unrecorded matching pins.

    Statuses are verified, failed, not_downloaded, counted (off-Hub image
    counts only, no hashes), or unverified (off-Hub with no expected counts).
    """
    specs = specs if specs is not None else DATASET_SPECS
    results = []
    for spec in specs:
        if only is not None and spec.name not in only:
            continue
        dataset_dir = Path(output_dir_root) / spec.output_dir
        was_recorded = spec.revision is not None and same_revision(
            recorded_revision(dataset_dir), spec.revision
        )
        if not is_downloaded(spec, output_dir_root):
            results.append(DownloadResult(spec.name, "not_downloaded"))
        elif spec.revision is None and spec.split_counts:
            progress_fn(f"{spec.name}: counting images in {dataset_dir} ...")
            if mismatch := count_mismatch(spec, output_dir_root):
                results.append(DownloadResult(spec.name, "failed", mismatch))
            else:
                counts = ", ".join(
                    f"{pattern.split('/')[0]} {expected:,}"
                    for pattern, expected in spec.split_counts
                )
                results.append(
                    DownloadResult(
                        spec.name,
                        "counted",
                        f"counts only, not hashed: {counts}",
                    )
                )
        elif spec.revision is None:
            results.append(
                DownloadResult(
                    spec.name,
                    "unverified",
                    "not a Hub mirror and no expected counts",
                )
            )
        elif mismatch := revision_mismatch(
            spec,
            output_dir_root,
            hub_api=hub_api,
            rehash=rehash,
            progress_fn=progress_fn,
        ):
            results.append(DownloadResult(spec.name, "failed", mismatch))
        else:
            how = "recorded at" if was_recorded and not rehash else "hashed,"
            results.append(
                DownloadResult(spec.name, "verified", f"{how} {spec.revision}")
            )
    return results

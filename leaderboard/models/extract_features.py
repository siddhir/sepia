"""Feature extraction into the HDF5 cache, and the stamp that keys the cache.

A cache lives at `features/{dataset}/{model}/{extract_mode}/features.h5`,
a path that says nothing about how a tile reached the encoder. Each
extraction therefore writes a fingerprint of the pipeline into the file
(`CacheStamp`), and a populated cache is refused unless its fingerprint
matches the current one (`BENCH_ALLOW_STALE_FEATURES=1` is the one
override, and it is recorded). `pipeline_fingerprint` says what is hashed;
`extraction_code_digest(key)`, the shared extraction code and the model's
own folder, is its code term.
"""

import hashlib
import io
import json
import os
import tokenize
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Literal

from loguru import logger

from leaderboard.models.backbone import autocast_dtype
from leaderboard.models.model_objects import ModelObjects
from sepia.datasets.protocols import SlideDataset
from sepia.features.extract import (
    extract_and_store_features,
    extract_slide_tile_features,
    make_image_extraction_fn,
)
from sepia.storage.base import FeaturesStorage
from sepia.utils import Path, sample_digest

# Escape hatch for a deliberate reuse of a cache whose fingerprint is
# missing (written before the fingerprint existed) or different. Never set
# it for a benchmark run; it exists so an operator can inspect one file by
# hand, and every session that uses it is stamped as such.
ALLOW_STALE_FEATURES_ENV = "BENCH_ALLOW_STALE_FEATURES"
# The sessions list lives in one HDF5 attribute, and a compact attribute
# holds at most 64 KiB, about 100 stamps: the 101st session's write would
# fail. The attribute keeps the most recent `MAX_EXTRACTION_SESSIONS`; the
# older ones are folded into a JSON summary (`CacheStamp.SESSIONS_DROPPED`)
# of how many were dropped, how many of them reused the cache under the
# override and which fingerprints they ran under, so
# `sepia.logging.capture_features_file` still sees a stale reuse that
# scrolled out of the list.
MAX_EXTRACTION_SESSIONS = 50
# Written by a pinned Hub download next to its data: the commit it fetched.
# The name `scripts.hub_revisions.REVISION_FILE` writes, spelled out here
# rather than imported because nothing under `sepia/` or `leaderboard/`
# imports from `scripts/`; a test keeps the two equal.
DATASET_REVISION_FILE = "_hf_revision.txt"
# The code every extraction runs, as repo-relative globs: the encoders and
# the extraction (`leaderboard/models/*.py`, less `__init__.py`, whose
# `MODELS` lists every model, so that adding one moves no digest), the
# extraction loops, the transforms, the dataset readers and the builders
# that turn the configs into the transforms and the dataset
# (`sepia/utils.py`). `extraction_code_digest(key)` hashes every file they
# match and the files of the model's own folder,
# `leaderboard/models/<key>/`.
EXTRACTION_CODE_FILES = (
    "leaderboard/models/*.py",
    "sepia/features/extract.py",
    "sepia/transforms/*.py",
    "sepia/datasets/*.py",
    "sepia/utils.py",
)
# The libraries that compute a feature vector, whose versions are stamped
# beside the fingerprint.
_EXTRACTION_DISTRIBUTIONS = ("torch", "torchvision", "timm", "transformers")
_REPO_ROOT = Path(__file__).resolve().parents[2]


def pipeline_fingerprint(
    config_model: dict,
    sample_ids: Sequence[str] | None = None,
    tile_counts: Mapping[str, int] | None = None,
) -> tuple[str, str]:
    """
    (sha256, json) of everything that changes a stored feature vector.

    Hashed: the resolved `model_transform` (after `_apply_tile_target_size`,
    so the pinned size is inside it), the dataset-side `initial_transform`
    and `final_transform` around it, the dataset key and class, the
    `extract_mode`, the dataset's `tile_target_size`, the autocast dtype of
    the forward pass (`autocast_dtype`), the model's registry key
    (`model_key`), the digest of the extraction code
    (`extraction_code_digest(model_key)`: the shared code and the model's own
    folder), the
    extracted sample ids (slide ids in slide mode) and, in slide mode, each
    slide's tile count (`tile_counts`, from `slide_tile_counts`), and which
    copy of the cohort was read (`dataset_identity`). Upstream weights
    moving under the same Hub repository are not detected: nothing hashes
    the weights.

    Nothing machine-specific goes in: no `data_dir`, no absolute path, no
    library version. Caches are copied between machines, and a term that
    differs per machine would refuse every copied cache. The versions are
    stamped beside the fingerprint instead (`CacheStamp.VERSIONS`).

    `config_model` is the merged extraction config
    `_build_extraction_config` returns. The canonical JSON is returned with
    the digest and stored beside it, so a mismatch can be read, not just
    detected.
    """
    dataset = config_model.get("dataset") or {}
    extract = config_model.get("extract") or {}
    # The label processor rides inside `final_transform` but never touches
    # the image, so editing a label map must not refuse a cache.
    final_transform = dataset.get("final_transform")
    if isinstance(final_transform, dict):
        final_transform = {
            k: v for k, v in final_transform.items() if k != "label_processor"
        }
    source = {
        "model_transform": dataset.get("model_transform"),
        # The dataset-side halves of the pipeline change the tensor the
        # encoder sees as surely as the model's own: `StructuralTransform`
        # pads and resizes before `model_transform`, `Permute` lays it out
        # after.
        "initial_transform": dataset.get("initial_transform"),
        "final_transform": final_transform,
        # Which cohort, and which class reads it. The key and the class,
        # never `data_dir`, which differs per machine.
        "dataset_key": config_model.get("dataset_key"),
        "dataset_class": f"{dataset.get('source')}.{dataset.get('type')}",
        "extract_mode": extract.get("extract_mode", "cls"),
        "tile_target_size": config_model.get("tile_target_size"),
        # float16 on CUDA, float32 elsewhere, the encoders' own rule: a
        # cache extracted on CPU holds other vectors than one extracted on
        # a GPU.
        "autocast_dtype": autocast_dtype(extract.get("device")),
        # Which model, by its key in `leaderboard.models.MODELS`, stamped
        # by `_build_extraction_config` rather than read off the cache path.
        "model_key": config_model.get("model_key"),
        # What is being extracted, order-free: a cohort re-split under the
        # same path must not resume onto the old cache. In slide mode these
        # are slide ids only, so `tile_counts` catches a cohort re-tiled
        # over the same slides.
        "samples": sample_digest(sample_ids),
        "tile_counts": _tile_count_digest(tile_counts),
        # The code that produced the vectors, the model's file included.
        "extraction_code_digest": extraction_code_digest(
            config_model.get("model_key")
        ),
        # The pixels: ids and tile counts survive a re-download at a new
        # pin.
        "dataset_identity": dataset_identity(config_model),
    }
    canonical = json.dumps(source, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode()).hexdigest(), canonical


def _tile_count_digest(tile_counts: Mapping[str, int] | None) -> dict | None:
    """Count, total tiles and sha256 of the sorted `id<TAB>count` lines."""
    if tile_counts is None:
        return None
    lines = sorted(f"{sid}\t{int(n)}" for sid, n in tile_counts.items())
    return {
        "n": len(lines),
        "tiles": sum(int(n) for n in tile_counts.values()),
        "sha256": hashlib.sha256("\n".join(lines).encode()).hexdigest(),
    }


def dataset_identity(config_model: dict) -> dict | None:
    """
    Which copy of the cohort `config_model`'s `dataset.data_dir` holds.

    The extracted ids and tile counts survive a re-download at a new pin,
    and image-mode cohorts have no other content term. A
    pinned Hub download records the commit it fetched in `_hf_revision.txt`,
    which names the bytes. The cohorts fetched from Zenodo or Google Drive
    record nothing, so their `metadata.csv` (`dataset.metadata_path`, else
    `data_dir/metadata.csv`) stands in: its row count and the sha256 of its
    sorted lines, since mihic's rows follow the order the filesystem listed
    the images in, which is not the same on every machine.

    A Hub download made before the pins has no record until
    `scripts.setup_repo verify-datasets` writes one, so its identity, and
    with it the fingerprint, changes then: extract after verifying.

    Returns
    -------
    dict | None
        `{"hub_revision": sha}`, or `{"metadata_csv": {"rows", "sha256"}}`,
        or None when the config names no `data_dir` or it holds neither
        file (logged as a warning each time, which can be a few times per
        extraction: the fingerprint is computed more than once). Nothing
        machine-specific: no path.
    """
    dataset = config_model.get("dataset") or {}
    data_dir = dataset.get("data_dir")
    if not data_dir:
        return None
    revision_file = Path(data_dir) / DATASET_REVISION_FILE
    if revision_file.is_file():
        return {"hub_revision": revision_file.read_text().strip()}
    metadata = Path(
        dataset.get("metadata_path")
        or Path(data_dir) / dataset.get("metadata_name", "metadata.csv")
    )
    if not metadata.is_file():
        # Warned, not refused, so a cohort with no record still extracts.
        logger.warning(
            f"{data_dir} holds neither {DATASET_REVISION_FILE} nor "
            f"{metadata}, so the features cache cannot record which copy "
            "of the cohort it was extracted from (dataset_identity null). "
            "Run `make verify-datasets`, then extract: the record it "
            "writes changes the fingerprint, and a cache extracted "
            "before it is refused after it."
        )
        return None
    lines = sorted(metadata.read_text().splitlines())
    return {
        "metadata_csv": {
            # Less the header.
            "rows": max(len(lines) - 1, 0),
            "sha256": hashlib.sha256("\n".join(lines).encode()).hexdigest(),
        }
    }


def slide_tile_counts(dataset) -> dict[str, int]:
    """
    Tiles per slide of a slide-mode dataset, for the fingerprint.

    Uses the dataset's `get_tile_count(idx)` when it has one (the parquet
    bag datasets read it off the file footer, so this costs one small read
    per slide), and otherwise counts the tile dataset it would extract.
    A count rather than a content hash: hashing every tile's bytes would
    read the whole cohort before each resume, and a re-tiling changes the
    counts.
    """
    count = getattr(dataset, "get_tile_count", None)
    counts: dict[str, int] = {}
    for idx in range(len(dataset)):
        slide_id = str(dataset.get_id_from_index(idx))
        counts[slide_id] = int(
            count(idx)
            if count is not None
            else len(dataset.get_tile_dataset(idx))
        )
    return counts


def _normalised_source(source: str) -> str:
    """
    The token stream of `source` without comments, docstrings or blank lines.

    Tokens rather than `ast.dump`, whose output differs between the Python
    versions CI runs (3.10-3.12). Python 3.12 splits an f-string into
    several tokens where earlier versions emit one; each f-string is put
    back as its source text, so the result is the same on all three.
    """
    lines = source.splitlines(keepends=True)

    def text(start, end) -> str:
        (r0, c0), (r1, c1) = start, end
        if r0 == r1:
            return lines[r0 - 1][c0:c1]
        return (
            lines[r0 - 1][c0:]
            + "".join(lines[r0 : r1 - 1])
            + lines[r1 - 1][:c1]
        )

    fstring_start = getattr(tokenize, "FSTRING_START", None)
    fstring_end = getattr(tokenize, "FSTRING_END", None)
    statements: list[list[tuple[int, str]]] = [[]]
    depth, opened = 0, (0, 0)
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if fstring_start is not None and tok.type == fstring_start:
            if depth == 0:
                opened = tok.start
            depth += 1
            continue
        if depth:
            if tok.type == fstring_end:
                depth -= 1
                if depth == 0:
                    statements[-1].append((
                        tokenize.STRING,
                        text(opened, tok.end),
                    ))
            continue
        if tok.type in (tokenize.COMMENT, tokenize.NL, tokenize.ENDMARKER):
            continue
        if tok.type == tokenize.NEWLINE:
            statements.append([])
            continue
        if tok.type == tokenize.INDENT:
            statements[-1].append((tok.type, "<INDENT>"))
        elif tok.type == tokenize.DEDENT:
            statements[-1].append((tok.type, "<DEDENT>"))
        else:
            statements[-1].append((tok.type, tok.string))

    kept: list[str] = []
    for statement in statements:
        body = [
            t
            for t in statement
            if t[0] not in (tokenize.INDENT, tokenize.DEDENT)
        ]
        # A statement that is nothing but a string literal is a docstring
        # (or a no-op): drop it, keep the indentation it carried.
        if body and all(t[0] == tokenize.STRING for t in body):
            statement = [t for t in statement if t not in body]
        kept.append(" ".join(t[1] for t in statement))
    return "\n".join(k for k in kept if k)


def _extraction_code_paths(key: str | None = None) -> list[str]:
    """The repo-relative POSIX paths of model `key`'s extraction code,
    sorted: what `EXTRACTION_CODE_FILES` match, less
    `leaderboard/models/__init__.py`, and every Python file under
    `leaderboard/models/<key>/` (none without a key).
    """
    patterns = list(EXTRACTION_CODE_FILES)
    if key:
        patterns.append(f"leaderboard/models/{key}/**/*.py")
    return sorted(
        {
            path.relative_to(_REPO_ROOT).as_posix()
            for pattern in patterns
            for path in _REPO_ROOT.glob(pattern)
            if path.is_file()
        }
        - {"leaderboard/models/__init__.py"}
    )


def extraction_code_digest(key: str | None = None) -> str:
    """
    sha256 of model `key`'s extraction code: for each file of
    `_extraction_code_paths(key)`, in sorted repo-relative POSIX path order,
    the path, a NUL byte, the file's normalised source and a NUL byte.

    The source is normalised by `_normalised_source`, so a comment,
    docstring or blank-line edit leaves the digest where it was and any
    other edit moves it. A change to a shared file (`EXTRACTION_CODE_FILES`)
    therefore refuses every cache, a change to a model's folder that model's
    caches only, and adding a model none. A label-only edit in a dataset
    reader moves every digest too: the rule has no manual list of what can
    move a vector.
    """
    digest = hashlib.sha256()
    for path in _extraction_code_paths(key):
        source = (_REPO_ROOT / path).read_text()
        digest.update(path.encode() + b"\0")
        digest.update(_normalised_source(source).encode() + b"\0")
    return digest.hexdigest()


def _extraction_versions() -> dict[str, str]:
    """Installed versions of the libraries that compute a feature vector."""
    from importlib import metadata

    versions: dict[str, str] = {}
    for name in _EXTRACTION_DISTRIBUTIONS:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return versions


def _gpu_name(device: str) -> str | None:
    """The CUDA device's name, or None off CUDA."""
    if not str(device).startswith("cuda"):
        return None
    try:
        import torch

        return torch.cuda.get_device_name(torch.device(device))
    except Exception as e:  # noqa: BLE001 -- the stamp is best-effort
        logger.warning(f"Could not read the GPU name: {e!r}")
        return None


class CacheStamp:
    """
    The provenance an extraction writes into a features file's root
    attributes, and the check that refuses a cache of another pipeline.

    Built for one extraction: the storage, and the fingerprint of its
    config, sample ids and tile counts (`pipeline_fingerprint`). The
    attribute names are the class constants below; `sepia.logging.
    capture_features_file` reads the same names into the run's provenance.

    - `FINGERPRINT` and `SOURCE`: the digest and its canonical JSON;
    - `VERSIONS`: the library versions the cache was extracted under, as
      JSON, beside the fingerprint, not in it: a torch patch release would
      otherwise refuse every existing cache, and which stack produced the
      vectors only needs to be readable;
    - `DATASET_IDENTITY`: which copy of the cohort the vectors were
      computed from (`dataset_identity`), as JSON, hashed into the
      fingerprint and stamped beside it;
    - `SESSIONS`: one entry per extraction session that wrote to the cache
      (or reused it under `ALLOW_STALE_FEATURES_ENV`), as a JSON list:
      which commit and GPU wrote which share of the vectors and whether the
      fingerprint matched (the machine's hostname is not recorded). Without
      it a cache started on one GPU and resumed on another reads the same
      as a clean one. A resume with nothing left to extract writes nothing,
      so the many training jobs that open a finished cache keep it
      read-only. `SESSIONS_DROPPED` summarises the sessions beyond
      `MAX_EXTRACTION_SESSIONS`.
    """

    FINGERPRINT = "pipeline_fingerprint"
    SOURCE = "pipeline_fingerprint_source"
    VERSIONS = "extraction_library_versions"
    DATASET_IDENTITY = "dataset_identity"
    SESSIONS = "extraction_sessions"
    SESSIONS_DROPPED = "extraction_sessions_dropped"

    def __init__(
        self,
        storage: FeaturesStorage,
        config_model: dict,
        sample_ids: Sequence[str] | None = None,
        tile_counts: Mapping[str, int] | None = None,
    ):
        self.storage = storage
        self.fingerprint, self.source = pipeline_fingerprint(
            config_model, sample_ids, tile_counts
        )

    def read(self, name: str) -> str | None:
        """The root attribute `name` as a string, None when absent."""
        value = self.storage.get_metadata().get(name)
        if isinstance(value, bytes):
            value = value.decode()
        return value

    def write(self) -> None:
        """Stamp the current fingerprint, its source, the library versions
        and the dataset identity.
        """
        self.storage.set_metadata({
            self.FINGERPRINT: self.fingerprint,
            self.SOURCE: self.source,
            self.VERSIONS: json.dumps(_extraction_versions(), sort_keys=True),
            self.DATASET_IDENTITY: json.dumps(
                json.loads(self.source)["dataset_identity"], sort_keys=True
            ),
        })

    def check(
        self, features_path: Path
    ) -> Literal["new", "matched", "stale_allowed"]:
        """
        Refuse to resume a populated cache written under another pipeline.

        An empty cache is stamped with the current fingerprint and
        extraction proceeds. A populated cache must carry the same
        fingerprint; one that carries none (written before the stamp, or by
        an overwrite that never finished) is treated as stale too, since
        the vectors cannot say which pipeline produced them.
        `BENCH_ALLOW_STALE_FEATURES=1` downgrades the refusal to a warning.
        A matching cache stamped under other library versions is resumed
        with a warning.

        Returns
        -------
        str
            "new" for an empty cache (now stamped), "matched", or
            "stale_allowed" when the override accepted a mismatch; recorded
            in the session stamp.

        Raises
        ------
        RuntimeError
            On a populated cache with a missing or different fingerprint.
        """
        stored = self.read(self.FINGERPRINT)

        if not self.storage.list_samples():
            self.write()
            return "new"

        if stored == self.fingerprint:
            self._warn_on_version_drift(features_path)
            return "matched"

        stored_source = self.read(self.SOURCE) or "<none recorded>"
        message = (
            f"Refusing to resume the features cache at {features_path}: it "
            f"was extracted under a different pipeline (stored fingerprint "
            f"{stored or 'MISSING'}, current {self.fingerprint}).\n"
            f"  stored:  {stored_source}\n"
            f"  current: {self.source}\n"
            "Delete the file (or set extract.resume_mode: overwrite) to "
            "re-extract, or set BENCH_ALLOW_STALE_FEATURES=1 to reuse it "
            "anyway. A MISSING stamp on a populated cache can also mean an "
            "overwrite that never finished: the stamp is written only once "
            "it has."
        )
        if os.environ.get(ALLOW_STALE_FEATURES_ENV, "") == "1":
            logger.warning(
                message
                + f" -- continuing because {ALLOW_STALE_FEATURES_ENV}=1."
            )
            return "stale_allowed"
        raise RuntimeError(message)

    def _warn_on_version_drift(self, features_path: Path) -> None:
        """
        Warn when a resume is about to append under other library versions.

        Not a refusal: the versions are deliberately outside the
        fingerprint. But a cache whose first half was written by one torch
        and its second half by another is worth a line in the log.
        """
        stored = self.read(self.VERSIONS)
        if stored is None:
            return
        current = json.dumps(_extraction_versions(), sort_keys=True)
        if stored != current:
            logger.warning(
                f"Resuming the features cache at {features_path} under "
                f"other library versions than it was started with (stored "
                f"{stored}, current {current})."
            )

    def sessions(self) -> list[dict]:
        """The `SESSIONS` list, empty when absent."""
        raw = self.read(self.SESSIONS)
        return list(json.loads(raw)) if raw else []

    def dropped_sessions(self) -> dict:
        """The `SESSIONS_DROPPED` summary, zero when absent."""
        raw = self.read(self.SESSIONS_DROPPED)
        dropped = {"count": 0, "stale_allowed": 0, "pipeline_fingerprints": []}
        if raw:
            dropped.update(json.loads(raw))
        return dropped

    def write_session(
        self,
        device: str,
        resume_mode: str,
        fingerprint_status: str,
    ) -> int:
        """
        Append this session's stamp to the cache before it writes; return
        its index for `finish_session`.

        Written first and completed last, so a session that dies halfway
        still says who wrote the vectors it left (`finished_at` stays
        null). The commit comes from the run logger's own resolution, so it
        honours `BENCH_GIT_COMMIT` exactly as the run record does.
        """
        from sepia.logging import _capture_git_state

        git = _capture_git_state()
        sessions = self.sessions()
        sessions.append({
            "started_at": datetime.now(timezone.utc).isoformat(),
            "finished_at": None,
            "resume_mode": resume_mode,
            "git_commit": git["git_commit"],
            "git_commit_source": git["git_commit_source"],
            "device": str(device),
            "gpu": _gpu_name(device),
            "pipeline_fingerprint": self.fingerprint,
            # "new" (empty cache), "matched", "stale_allowed" (a mismatch
            # the override accepted) or "overwrite".
            "fingerprint_status": fingerprint_status,
            "allow_stale_features": (
                os.environ.get(ALLOW_STALE_FEATURES_ENV, "") == "1"
            ),
            "samples_before": len(self.storage.list_samples()),
            "samples_written": None,
        })
        self._store_sessions(sessions)
        # The newest stamp is last whether or not older ones were dropped.
        return min(len(sessions), MAX_EXTRACTION_SESSIONS) - 1

    def finish_session(self, index: int, samples_written: int) -> None:
        """Complete the stamp `write_session` appended."""
        sessions = self.sessions()
        sessions[index]["finished_at"] = datetime.now(timezone.utc).isoformat()
        sessions[index]["samples_written"] = samples_written
        self._store_sessions(sessions)

    def _store_sessions(self, sessions: list[dict]) -> None:
        """Store `sessions`, folding all but the newest
        `MAX_EXTRACTION_SESSIONS` into the dropped summary first.
        """
        excess = len(sessions) - MAX_EXTRACTION_SESSIONS
        metadata = {}
        if excess > 0:
            dropped = self.dropped_sessions()
            for session in sessions[:excess]:
                dropped["count"] += 1
                if session.get("fingerprint_status") == "stale_allowed" or (
                    session.get("allow_stale_features")
                ):
                    dropped["stale_allowed"] += 1
                digest = session.get("pipeline_fingerprint")
                if digest and digest not in dropped["pipeline_fingerprints"]:
                    dropped["pipeline_fingerprints"].append(digest)
            metadata[self.SESSIONS_DROPPED] = json.dumps(dropped)
            sessions = sessions[excess:]
        metadata[self.SESSIONS] = json.dumps(sessions)
        self.storage.set_metadata(metadata)


def _has_work(
    storage: FeaturesStorage,
    sample_ids: Sequence[str] | None,
    resume_mode: str,
) -> bool:
    """Whether this session will write any vector (True when unknown)."""
    if resume_mode == "overwrite" or sample_ids is None:
        return True
    return bool(set(map(str, sample_ids)) - set(storage.list_samples()))


def _log_resumed_cache(storage: FeaturesStorage, features_path: Path):
    """
    Log what a resume is about to reuse (sample count, creation time,
    format, feature shape); nothing for an empty cache.

    Runs after `CacheStamp.check` has accepted the file, so it only
    records, it never refuses.
    """
    existing_samples = storage.list_samples()
    if not existing_samples:
        return

    metadata = storage.get_metadata()
    created_at = metadata.get("created_at", "unknown")
    format_version = metadata.get("format_version", "unknown")
    feature_shape = storage.get_statistics().get("feature_shape", "unknown")

    logger.info(
        f"Resuming the features cache at {features_path} "
        f"({len(existing_samples)} samples already stored, "
        f"created_at={created_at}, format_version={format_version}, "
        f"feature_shape={feature_shape}); its pipeline fingerprint matches "
        "the current config."
    )


def extract_features(
    features_path: Path,
    config_dataset: dict,
    config_model: dict,
    objects: ModelObjects,
):
    """
    Extract features into `objects.storage`.

    `config_dataset["extraction_mode"]` picks the loop (`image_key` names
    the image in a batch):

    - "image": one DataLoader loop, one feature vector per sample.
    - "slide": per slide, tile inference is batched within the slide (the
      readers' caching and the assembled feature array have their own
      memory behaviour).

    `config_model["extract"]["resume_mode"]` says what happens when the
    storage file already holds features:

    - "resume" (default): skip already-stored samples, process the rest.
    - "skip": do nothing if any sample is present -- after checking the
      cache's fingerprint (`CacheStamp.check`), which refuses a cache
      written under another pipeline exactly as "resume" does. An empty
      cache is extracted.
    - "overwrite": empty the cache and re-extract everything. The
      fingerprint is stamped only once extraction has finished, so a run
      that dies halfway leaves an unstamped cache that "resume" and "skip"
      refuse, instead of a stamped mix of old and new vectors.
    """
    resume_mode: Literal["resume", "skip", "overwrite"] = config_model[
        "extract"
    ].get("resume_mode", "resume")
    if resume_mode not in ("resume", "skip", "overwrite"):
        raise ValueError(
            f"resume_mode must be 'resume', 'skip', or 'overwrite', "
            f"got {resume_mode!r}."
        )

    dataset = objects.dataloader.dataset
    extraction_mode = config_dataset["extraction_mode"]
    sample_ids = getattr(dataset, "sample_ids", None)
    tile_counts = (
        slide_tile_counts(dataset)
        if extraction_mode == "slide" and isinstance(dataset, SlideDataset)
        else None
    )

    stamp = CacheStamp(objects.storage, config_model, sample_ids, tile_counts)

    # `skip` checks the fingerprint like `resume` and extracts into an
    # empty cache, so it does not train on whatever the file holds unless
    # `BENCH_ALLOW_STALE_FEATURES` accepts a mismatch.
    status: str
    if resume_mode == "skip" and objects.storage.list_samples():
        status = stamp.check(features_path)
        if status == "stale_allowed":
            # Nothing is written, but the file must still say it was used
            # against its fingerprint.
            index = stamp.write_session(objects.device, resume_mode, status)
            stamp.finish_session(index, samples_written=0)
        logger.warning(
            f"resume_mode='skip': storage at {features_path} already "
            f"contains features — skipping extraction."
        )
        return

    if resume_mode == "overwrite":
        # Emptied first, so no id the new run no longer produces is left
        # behind; stamped last, so a crash halfway cannot leave a file that
        # claims the new pipeline over old vectors.
        logger.warning(f"Features at {features_path} will be overwritten.")
        objects.storage.clear()
        status = "overwrite"
    else:
        logger.info("Resuming features extraction.")
        status = stamp.check(features_path)
        _log_resumed_cache(storage=objects.storage, features_path=features_path)

    # Stamp the session only when it writes, or reuses a stale cache: a
    # finished cache resumed by every training job stays read-only.
    session = (
        stamp.write_session(objects.device, resume_mode, status)
        if status == "stale_allowed"
        or _has_work(objects.storage, sample_ids, resume_mode)
        else None
    )

    logger.info(f"Extracting features into {features_path}.")

    if extraction_mode == "image":
        extraction_fn = make_image_extraction_fn(
            model=objects.model,
            device=objects.device,
            image_key=config_dataset["image_key"],
        )
        result = extract_and_store_features(
            extraction_fn=extraction_fn,
            dataloader=objects.dataloader,
            storage=objects.storage,
            resume=(resume_mode == "resume"),
        )

    elif extraction_mode == "slide":
        if not isinstance(dataset, SlideDataset):
            raise ValueError(f"Dataset {dataset!r} is not a SlideDataset.")

        result = extract_slide_tile_features(
            model=objects.model,
            slide_dataset=dataset,
            storage=objects.storage,
            device=objects.device,
            batch_size=config_model["extract"]["batch_size"],
            image_key=config_dataset["image_key"],
            resume=(resume_mode == "resume"),
        )

    else:
        raise ValueError(f"Unknown extraction mode: {extraction_mode!r}.")

    if resume_mode == "overwrite":
        stamp.write()
    if session is not None:
        stamp.finish_session(session, samples_written=len(result["processed"]))

    logger.info(f"Finished extracting features into {features_path}.")

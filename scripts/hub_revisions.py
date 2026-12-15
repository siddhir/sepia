"""Pinned Hub dataset revisions and download-integrity checks.

Downloads pass these commits as --revision and record _hf_revision.txt.
Unrecorded parquet files are hashed against the pin before reuse. A record
of a commit that a Hub history squash replaced by the pin
(`SQUASHED_REVISIONS`) counts as a record of the pin.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable
from pathlib import Path

#: repo id -> pinned commit (a full sha).
HUB_DATASET_REVISIONS: dict[str, str] = {
    "wearewaiv/adel-her2": "25231c0245f512fe85ed0d20e54fff03f4da151d",
    "wearewaiv/cish": "081c156341b24257e5e058dc1c88061c0915455f",
    "wearewaiv/her2match": "f2fd2a8ff43a77f2aa11eeb831bd9d910430c25c",
    "wearewaiv/ftu_256_mpp1_nolung": "6b37c8f313f5d18fb0a9bf4d0a051da65423144c",
    "wearewaiv/lynsec_256_20X": "6382eed33ba41f1d93db57312ecabdf0cb485422",
    "wearewaiv/deepliif_256_20X": "014fb51418a9bf369e0e7f4e2350573f3d003a05",
    "wearewaiv/deepliif_bc_256_20X": (
        "fd0f310bf0980ab68ffcbab1a9766515238d0c1a"
    ),
    "wearewaiv/lysto_256": "1b9c8d86567b8dc03d490177961664b454c76a90",
    "wearewaiv/msk_lung_pdl1": "5e31789440f85513350d0eadb6356b27e97e442e",
    "wearewaiv/hancock": "afed211c9bfddf17312ee19317a245f124dca666",
    "wearewaiv/impress_her2": "f3af786499e25a96c6db0a6ec1208b48614a4179",
    "wearewaiv/endonuke": "c32dd9073cf889486c108cfd95dbd5e1b18fb9d6",
    "wearewaiv/rumc_pdl1": "7ce2bc55a630ae8418515e435642b7a1036cfae3",
    "wearewaiv/rumc_nuclei": "bfa5403cf70fb1d52d2f4248e7b5425813e629db",
    "wearewaiv/pan_tumor_tlymph": "8f6a11b7a477d518438071a889abe8911180ee47",
    "wearewaiv/patherea": "19fdab2d90f4e3397b48197cdd55c11e4fad28e0",
    "wearewaiv/precise_256_20X": "9c9d5ec7f9620f96d3ca4b960e6e495751e41945",
    "wearewaiv/dlbcl_morph_tma": "4c88e07ba055328340d8af56a753871fce9062fd",
    "SchuefflerLab/tum-her2-twoscans": (
        "033b494bb8da4593dddb933fd60f682035cc33d7"
    ),
}

#: The commit each wearewaiv mirror was pinned at -> the commit that replaced
#: it when the mirror's Hub history was squashed to one commit (10 December
#: 2026). Only the card and its images changed after those pins, so both
#: commits hold the same data files, byte for byte. A download recorded at the
#: old commit is kept as it is: its record, part of the features-cache
#: fingerprint (`dataset_identity`), is not rewritten.
SQUASHED_REVISIONS: dict[str, str] = {
    # adel-her2
    "1ce8339c8a7539e58e87e027893d5dabcd8818b4": "25231c0245f512fe85ed0d20e54fff03f4da151d",
    # cish
    "f23194b68bacf2df14b1a95f6e479682508b292e": "081c156341b24257e5e058dc1c88061c0915455f",
    # her2match
    "58b6dee841fe44d350e4e3a525f5e4adca6faa43": "f2fd2a8ff43a77f2aa11eeb831bd9d910430c25c",
    # ftu_256_mpp1_nolung
    "22791fd4769f53868a066ce361fb9faf988e4154": "6b37c8f313f5d18fb0a9bf4d0a051da65423144c",
    # lynsec_256_20X
    "e07bb089cb2c83700d2775fd2a8d2bb3a2ff18ae": "6382eed33ba41f1d93db57312ecabdf0cb485422",
    # deepliif_256_20X
    "d136e26b5391640673c06a3e7a04712746508d01": "014fb51418a9bf369e0e7f4e2350573f3d003a05",
    # deepliif_bc_256_20X
    "addaa0907b6eb35635388d711fe8b0e41c8d0c6d": "fd0f310bf0980ab68ffcbab1a9766515238d0c1a",
    # lysto_256
    "afaebeb3eb45715d0dce03ea9414f951b13f5ef1": "1b9c8d86567b8dc03d490177961664b454c76a90",
    # msk_lung_pdl1
    "b04c17d50d9b5283b85f27296084ceb80967eb30": "5e31789440f85513350d0eadb6356b27e97e442e",
    # hancock
    "bd739b3a587d5054a2fdf78d3169c85e3dee5d0c": "afed211c9bfddf17312ee19317a245f124dca666",
    # impress_her2
    "21a114fd911ce727d9c5d7ab247891b193814cce": "f3af786499e25a96c6db0a6ec1208b48614a4179",
    # endonuke
    "bab6e9ee09cea8596ef63cdcf98e3642622b9425": "c32dd9073cf889486c108cfd95dbd5e1b18fb9d6",
    # rumc_pdl1
    "b249f9430ff29bf8729f355f4bc24b4900d338a0": "7ce2bc55a630ae8418515e435642b7a1036cfae3",
    # rumc_nuclei
    "a644f15e69f6746049ce3bde07c14b7270587f70": "bfa5403cf70fb1d52d2f4248e7b5425813e629db",
    # pan_tumor_tlymph
    "600114dc60a0d5bbd00da136433a590d61af646c": "8f6a11b7a477d518438071a889abe8911180ee47",
    # patherea
    "be92761e8004d7ab521d7c3c295fd67a71dd30e3": "19fdab2d90f4e3397b48197cdd55c11e4fad28e0",
    # precise_256_20X
    "e6360034191ed7cde34398ed3c04c72069c537d0": "9c9d5ec7f9620f96d3ca4b960e6e495751e41945",
    # dlbcl_morph_tma
    "0fefa0683d7c599cd0f895bd3e7f50067e174966": "4c88e07ba055328340d8af56a753871fce9062fd",
}

#: TUM-HER2-TwoScans, the HER2 scanner tile set: adel's external HER2 tests and
#: own-slide robustness.
HER2_TILES_REPO_ID = "SchuefflerLab/tum-her2-twoscans"

#: Written by a pinned download next to its data: the commit it fetched, or
#: the commit a squash replaced by it (`SQUASHED_REVISIONS`).
REVISION_FILE = "_hf_revision.txt"


def pinned_revision(repo_id: str, revision: str | None = None) -> str:
    """`revision` if given, else `repo_id`'s pin; refuse an unpinned repo."""
    if revision:
        return revision
    if repo_id not in HUB_DATASET_REVISIONS:
        raise RuntimeError(
            f"{repo_id} has no pinned revision in "
            "scripts/hub_revisions.HUB_DATASET_REVISIONS; pass --revision "
            "<40-hex commit>."
        )
    return HUB_DATASET_REVISIONS[repo_id]


def recorded_revision(out: Path) -> str | None:
    """The commit `out`'s `_hf_revision.txt` records, or None."""
    recorded_file = Path(out) / REVISION_FILE
    if not recorded_file.exists():
        return None
    return recorded_file.read_text().strip()


def same_revision(recorded: str | None, revision: str) -> bool:
    """Whether a download recorded at `recorded` holds `revision`'s data.

    True for the same commit, or for a commit that a squash replaced by
    `revision` (`SQUASHED_REVISIONS`).
    """
    return recorded is not None and (
        recorded == revision or SQUASHED_REVISIONS.get(recorded) == revision
    )


def record_revision(out: Path, revision: str) -> None:
    """Record `revision`, keeping a record that already names its data."""
    if same_revision(recorded_revision(out), revision):
        return
    (Path(out) / REVISION_FILE).write_text(f"{revision}\n")


def check_recorded_revision(out: Path, repo_id: str, revision: str) -> None:
    """Refuse to resume a download made at another Hub revision."""
    recorded = recorded_revision(out)
    if recorded is not None and not same_revision(recorded, revision):
        raise RuntimeError(
            f"{out} holds {repo_id}@{recorded}, not the pinned {revision}. "
            "Delete the directory and download again."
        )


def resolve_commit(api, repo_id: str, revision: str) -> None:
    """Refuse a branch or tag: only a full commit sha pins anything."""
    resolved = api.dataset_info(repo_id, revision=revision).sha
    if resolved != revision:
        raise RuntimeError(
            f"{repo_id}@{revision} resolved to {resolved}; pass a full commit "
            "sha, not a branch or tag."
        )


def is_parquet(path: str) -> bool:
    return path.endswith(".parquet")


def hub_file_digests(
    api, repo_id: str, revision: str, select: Callable[[str], bool] = is_parquet
) -> dict[str, tuple[str, str]]:
    """Hub path -> (algorithm, digest) of each selected file at `revision`.

    LFS files carry their content sha256; a file stored in git carries only
    its git blob id, a sha1 over a "blob <size>" header, a NUL and the bytes.
    """
    digests = {}
    for entry in api.list_repo_tree(
        repo_id, repo_type="dataset", revision=revision, recursive=True
    ):
        # Folders have neither `lfs` nor `blob_id`.
        if not hasattr(entry, "blob_id") or not select(entry.path):
            continue
        lfs = getattr(entry, "lfs", None)
        if lfs is not None:
            sha256 = lfs["sha256"] if isinstance(lfs, dict) else lfs.sha256
            digests[entry.path] = ("sha256", sha256)
        else:
            digests[entry.path] = ("git-sha1", entry.blob_id)
    return digests


def file_digest(path: Path, algorithm: str) -> str:
    """`algorithm` ("sha256" or "git-sha1") of the file at `path`."""
    if algorithm == "sha256":
        digest = hashlib.sha256()
    else:
        digest = hashlib.sha1()  # noqa: S324 -- git's blob id, not security
        digest.update(f"blob {Path(path).stat().st_size}\0".encode())
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compare_flat_download(
    out: Path,
    expected: dict[str, tuple[str, str]],
    allow_missing: bool = False,
) -> list[str]:
    """Return missing, changed or extra files after flattening Hub paths to basenames.

    Reject duplicate basenames. Datasets read all top-level parquets, so
    extras matter; allow_missing permits incomplete downloads to resume.
    """
    out = Path(out)
    by_name: dict[str, tuple[str, tuple[str, str]]] = {}
    for hub_path, digest in expected.items():
        name = Path(hub_path).name
        if name in by_name:
            raise RuntimeError(
                f"{hub_path} and {by_name[name][0]} flatten to the same {name}."
            )
        by_name[name] = (hub_path, digest)
    problems = []
    for name, (hub_path, (algorithm, want)) in sorted(by_name.items()):
        local = out / name
        if not local.exists():
            if not allow_missing:
                problems.append(f"missing {name} ({hub_path})")
            continue
        if file_digest(local, algorithm) != want:
            problems.append(f"{name}: {algorithm} differs from {hub_path}")
    suffixes = {Path(name).suffix for name in by_name} or {".parquet"}
    for local in sorted(out.iterdir()):
        if (
            local.is_file()
            and local.suffix in suffixes
            and local.name not in by_name
        ):
            problems.append(f"{local.name} is not on the Hub at this revision")
    return problems


def start_pinned_download(
    api, out: Path, repo_id: str, revision: str | None
) -> tuple[str, list[str]]:
    """Return (full commit, files), rejecting a different recorded revision or a tag.

    Hash unrecorded local parquets before reuse; record them only after download.
    """
    revision = pinned_revision(repo_id, revision)
    out = Path(out)
    check_recorded_revision(out, repo_id, revision)
    resolve_commit(api, repo_id, revision)
    if recorded_revision(out) is None and any(out.glob("*.parquet")):
        problems = compare_flat_download(
            out,
            hub_file_digests(api, repo_id, revision),
            allow_missing=True,
        )
        if problems:
            raise RuntimeError(
                f"{out} has files from another revision than {repo_id}@"
                f"{revision}: {summarise(problems)}. Delete the directory "
                "and download again."
            )
    files = list(
        api.list_repo_files(repo_id, repo_type="dataset", revision=revision)
    )
    return revision, files


def fetch_flat(repo_id: str, remote: str, revision: str, out: Path) -> Path:
    """`out/<basename of remote>`, fetched at `revision` unless already there.

    `hf_hub_download` nests the file under its Hub folder (`data/`) inside
    `local_dir`; the download flattens it to the basename the dataset reads.
    """
    from huggingface_hub import hf_hub_download

    dest = Path(out) / Path(remote).name
    if not dest.exists():
        hf_hub_download(
            repo_id=repo_id,
            filename=remote,
            repo_type="dataset",
            revision=revision,
            local_dir=out,
        )
        if remote != dest.name:
            (Path(out) / remote).rename(dest)
    return dest


def summarise(problems: Iterable[str], limit: int = 8) -> str:
    """The first `limit` problems, then a count of the rest."""
    problems = list(problems)
    head = "; ".join(problems[:limit])
    if len(problems) > limit:
        head += f"; and {len(problems) - limit} more"
    return head

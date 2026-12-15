"""A pair's copied predictions: the copy record written beside them
and the check that a copy belongs to a pushed result.

`scripts/paired_bootstrap.py` calls `check_predictions_match_result`
before any bootstrap or paired test over copied predictions. The copy
record is written when a run's predictions are copied beside its pushed
result (`scripts/copy_run.py`); this module reads and checks it.
"""

from __future__ import annotations

import hashlib
import json

from sepia.utils import Path

#: Written beside each pair's copy: which run it is from, and every file's
#: size and sha256. Underscored so it can't collide with a runner output.
COPY_RECORD_NAME = "_copy_record.json"


def _sha256(path: Path) -> str:
    # Chunked by hand: `hashlib.file_digest` is 3.11+, and we support 3.10.
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path):
    try:
        with open(path) as f:  # type: ignore[call-overload]
            return json.load(f)
    except (OSError, ValueError):
        return None


class PredictionsMismatchError(ValueError):
    """A predictions copy is not the one that belongs to a pushed result."""


def check_predictions_match_result(
    result_json: Path | dict,
    predictions_dir: Path,
    verify_hashes: bool = True,
    allow_incomplete: bool = False,
) -> dict:
    """Assert a predictions copy belongs to a pushed result; return its
    copy record. Any bootstrap or paired test over copied predictions must
    call this first.

    `result_json` is `data/out/results/<dataset>/<model>/final_results.json`
    (or its parsed payload), `predictions_dir` the pair's copy, e.g.
    `results_predictions/<dataset>/<model>`. Raises
    `PredictionsMismatchError` when the copy's `run_timestamp` or
    `source_run_dir` differ from the result's, when the copy was made under
    `--allow-incomplete` (unless `allow_incomplete`), or when a recorded
    file is missing or, with `verify_hashes`, no longer has its sha256.
    """
    if isinstance(result_json, dict):
        payload, where = result_json, "the result"
    else:
        payload, where = _read_json(Path(result_json)), str(result_json)
    if not isinstance(payload, dict):
        raise PredictionsMismatchError(f"{where} is missing or unreadable.")
    record = _read_json(Path(predictions_dir) / COPY_RECORD_NAME)
    if not isinstance(record, dict):
        raise PredictionsMismatchError(
            f"{predictions_dir} has no readable {COPY_RECORD_NAME}."
        )
    errors = []
    for key in ("run_timestamp", "source_run_dir"):
        want, got = payload.get(key), record.get(key)
        if want is None:
            errors.append(
                f"{where} records no {key} (pushed before it was stored; "
                "push again)"
            )
        elif got != want:
            errors.append(f"{key}: result {want!r}, predictions {got!r}")
    if record.get("problems") and not allow_incomplete:
        errors.append(
            "the copy was made under --allow-incomplete: "
            + "; ".join(record["problems"])
        )
    for name, entry in sorted((record.get("files") or {}).items()):
        path = Path(predictions_dir) / name
        if not path.is_file():
            errors.append(f"{name}: in the copy record but missing")
        elif path.stat().st_size != entry.get("size"):
            errors.append(f"{name}: size differs from the copy record")
        elif verify_hashes and _sha256(path) != entry.get("sha256"):
            errors.append(f"{name}: sha256 differs from the copy record")
    if errors:
        raise PredictionsMismatchError(
            f"{predictions_dir} does not match {where}:\n  - "
            + "\n  - ".join(errors)
        )
    return record

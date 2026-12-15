"""Smoke-check rows and ordered sweeps that collect exceptions as failures."""

from __future__ import annotations

import traceback
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

from huggingface_hub.errors import GatedRepoError

OK = "ok"
FAILED = "failed"
SKIPPED = "skipped"


@dataclass
class SmokeResult:
    """Outcome of one item, identified by `name` and check `kind`.

    `detail` is a table-sized summary; `notes` are non-fatal findings.
    Failures retain the full `traceback` for verbose output. `SKIPPED`
    denotes a deliberate non-check and does not affect the exit code.
    """

    name: str
    kind: str
    status: str
    detail: str = ""
    notes: list[str] = field(default_factory=list)
    traceback: str = ""

    @property
    def failed(self) -> bool:
        """Whether this row should make the process exit non-zero."""
        return self.status == FAILED


def failure(name: str, kind: str, exc: BaseException) -> SmokeResult:
    """Return a failed row retaining the full traceback, or a skipped one
    for a gated repository whose gate the token has not accepted.

    `detail` uses the exception type and first message line, capped at 300
    characters for table display.
    """
    message = str(exc).strip().splitlines()
    first = message[0] if message else ""
    detail = f"{type(exc).__name__}: {first}"
    gated = isinstance(exc, GatedRepoError) or "gated repo" in str(exc)
    return SmokeResult(
        name=name,
        kind=kind,
        status=SKIPPED if gated else FAILED,
        detail=detail[:300],
        traceback="".join(
            traceback.format_exception(type(exc), exc, exc.__traceback__)
        ),
    )


def sweep(
    items: Iterable[str],
    check: Callable[[str], SmokeResult | Sequence[SmokeResult]],
    on_row: Callable[[SmokeResult], None] | None = None,
) -> list[SmokeResult]:
    """Check items in order, converting raised exceptions to failed rows.

    A check may return one row or a sequence, such as tile and dense model
    checks. Call `on_row` as each row arrives so progress remains visible.
    """
    rows: list[SmokeResult] = []
    for item in items:
        try:
            produced = check(item)
        except Exception as exc:  # noqa: BLE001 -- the point of the sweep
            produced = failure(item, "unknown", exc)
        batch = (
            [produced] if isinstance(produced, SmokeResult) else list(produced)
        )
        for row in batch:
            rows.append(row)
            if on_row is not None:
                on_row(row)
    return rows


def exit_code(rows: Sequence[SmokeResult]) -> int:
    """Return 1 when any row failed, else 0."""
    return 1 if any(row.failed for row in rows) else 0

"""
Suite-wide guard rails.

The only thing here is a tripwire on the number of collected tests. A
few modules under `tests/scripts/` import optional-extra packages
(opencv, openslide) transitively, so on an install without the `scripts`
extra they fail to collect, and a collection error stops pytest before it
runs any test. `make test` passes `--continue-on-collection-errors` so one
unimportable module cannot abort the run, but that alone would not catch
other ways the suite silently empties out (a broken root conftest, a
stray marker filter, a moved test root), which is what this checks.
"""

import os

import pytest

#: Environment variable carrying the floor, set by `make test`. Deliberately
#: opt-in: an ad-hoc `pytest -k something` run must stay free to collect a
#: single test without tripping anything.
_MIN_TESTS_ENV_VAR = "BENCH_MIN_TESTS"


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    """Fail the run if far fewer tests were collected than expected.

    `trylast` so this sees the list *after* pytest's own mark plugin has
    applied `-m` deselections -- the count checked is the count that will
    actually execute.
    """
    floor = os.environ.get(_MIN_TESTS_ENV_VAR)
    if not floor:
        return
    if len(items) < int(floor):
        raise pytest.UsageError(
            f"collected only {len(items)} tests, expected at least {floor} "
            f"(${_MIN_TESTS_ENV_VAR}). Either the suite lost a large chunk "
            f"of itself -- check the collection errors above -- or the floor "
            f"in the Makefile's `test` target needs lowering on purpose."
        )

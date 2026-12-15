"""The `slow` cases of tests/e2e run only when `-m` selects them.

Each one is a full benchmark run on synthetic data, minutes on a CPU, so a
run whose `-m` does not name `slow` (`make test`, `validate.yml`, a bare
`pytest`) reports them skipped. `.github/workflows/synthetic-benchmark.yml`
runs them:

    uv run pytest tests/e2e -m slow -v
"""

import pytest


def pytest_runtest_setup(item):
    if "slow" in item.keywords and "slow" not in item.config.option.markexpr:
        pytest.skip("a full benchmark run per case: select it with -m slow")

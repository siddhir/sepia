"""`BenchmarkLogger.run_dir` must be exclusive to one logger.

The run directory is named from a timestamp that resolves to the second. A
Slurm array starts many tasks at once, so two runs that share a (dataset,
model) can start in the same second. Were both to accept the same name (a
mkdir with `exist_ok=True`), each would overwrite the other's
`final_results.json`: a control landing on its own treatment, both jobs
exiting 0 and leaving a full, plausible-looking directory behind, with
nothing downstream able to detect it.
"""

from pathlib import Path

from sepia.logging import BenchmarkLogger


def _make(tmp_path: Path, name: str = "deepliif/uni2h") -> BenchmarkLogger:
    return BenchmarkLogger(experiment_name=name, output_dir=tmp_path)


def test_same_second_loggers_get_distinct_run_dirs(tmp_path, monkeypatch):
    """Two loggers built in the same second must not share a directory."""
    import sepia.logging as mod

    class _FrozenClock:
        @staticmethod
        def now():
            class _T:
                @staticmethod
                def strftime(fmt: str) -> str:
                    return "20260905_160910"

            return _T()

    monkeypatch.setattr(mod, "datetime", _FrozenClock)

    first = _make(tmp_path)
    second = _make(tmp_path)
    third = _make(tmp_path)

    dirs = [first.run_dir, second.run_dir, third.run_dir]
    assert len({str(d) for d in dirs}) == 3, f"loggers shared a run_dir: {dirs}"
    for d in dirs:
        assert d.is_dir()

    # The first keeps the plain timestamp; later ones step aside.
    assert first.run_dir.name == "20260905_160910"
    assert second.run_dir.name == "20260905_160910-2"
    assert third.run_dir.name == "20260905_160910-3"


def test_distinct_experiments_may_share_a_timestamp(tmp_path, monkeypatch):
    """The guard is per experiment, not global.

    Different (dataset, model) pairs write to different parents, so they
    are never in conflict and must not be pushed onto suffixed names.
    """
    import sepia.logging as mod

    class _FrozenClock:
        @staticmethod
        def now():
            class _T:
                @staticmethod
                def strftime(fmt: str) -> str:
                    return "20260905_160910"

            return _T()

    monkeypatch.setattr(mod, "datetime", _FrozenClock)

    a = _make(tmp_path, "cish/uni")
    b = _make(tmp_path, "lynsec_256_20X/uni")

    assert a.run_dir.name == "20260905_160910"
    assert b.run_dir.name == "20260905_160910"
    assert a.run_dir != b.run_dir

"""scripts/copy_run.py writes a copy the paired bootstrap accepts."""

import json

from scripts.copy_run import main
from scripts.predictions_record import check_predictions_match_result


def test_copy_matches_its_result(tmp_path):
    run = tmp_path / "out/results/adel/m/cls/benchmark/20260101_000000"
    (run / "predictions").mkdir(parents=True)
    (run / "final_results.json").write_text(json.dumps({"kappa": 0.5}))
    (run / "train_metrics.csv").write_text("epoch\n0\n")
    (run / "predictions/manifest.json").write_text("[]")
    (run / "predictions/internal_test__fold0__seed0.parquet").write_bytes(b"x")
    results, predictions = tmp_path / "results", tmp_path / "predictions"
    stale = predictions / "adel/m/old.parquet"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"old")
    flags = [
        "--results-root",
        str(results),
        "--predictions-root",
        str(predictions),
    ]
    main([str(run), "--dataset", "adel", "--model", "m", *flags])

    result = results / "adel/m/final_results.json"
    wrapper = json.loads(result.read_text())
    assert wrapper["metrics"] == {"kappa": 0.5}
    assert wrapper["run_timestamp"] == "20260101_000000"
    assert (results / "adel/m/train_metrics.csv").is_file()
    assert not stale.exists()
    record = check_predictions_match_result(result, predictions / "adel/m")
    assert sorted(record["files"]) == [
        "internal_test__fold0__seed0.parquet",
        "manifest.json",
    ]

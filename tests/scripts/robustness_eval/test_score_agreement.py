"""Cross-scanner score agreement of the adel heads."""

import numpy as np
import pandas as pd
import pytest

from scripts.robustness_eval.score_agreement import load_pairs, summarise


def _write(run, scanner, head, preds):
    ids = [f"a{s:07x}_d{d}" for s in (1, 2) for d in (0, 1)]
    probs = np.eye(4)[preds]
    df = pd.DataFrame({"sample_id": ids, "preds": preds})
    for k in range(4):
        df[f"probs_{k}"] = probs[:, k]
    (run / "predictions").mkdir(parents=True, exist_ok=True)
    df.to_parquet(
        run / "predictions" / f"test_her2_scanner_{scanner}__{head}.parquet"
    )


def test_identical_scores_agree_fully(tmp_path):
    _write(tmp_path, "gt450", "fold0__seed0", [0, 1, 2, 3])
    _write(tmp_path, "at2", "fold0__seed0", [0, 1, 2, 3])
    m = summarise(load_pairs(tmp_path), n_boot=20)["metrics"]
    assert m["agreement_qwk"]["mean"] == pytest.approx(1.0)
    assert (
        m["flip_rate"]["mean"] == 0 and m["expected_score_shift"]["mean"] == 0
    )


def test_flips_and_shift(tmp_path):
    _write(tmp_path, "gt450", "fold0__seed0", [0, 1, 2, 3])
    _write(tmp_path, "at2", "fold0__seed0", [0, 2, 2, 2])  # 1+->2+, 3+->2+
    _write(tmp_path, "gt450", "fold1__seed1", [0, 1, 2, 3])
    _write(tmp_path, "at2", "fold1__seed1", [0, 1, 2, 3])
    s = summarise(load_pairs(tmp_path), n_boot=50)
    m = s["metrics"]
    assert s["n_heads"] == 2 and s["n_slides"] == 2 and s["n_bags"] == 4
    assert m["flip_rate"]["mean"] == pytest.approx(0.25)  # (2/4 + 0) / 2
    assert m["flip_rate_low_high"]["mean"] == pytest.approx(0.125)
    assert m["flip_rate_3plus"]["mean"] == pytest.approx(0.125)
    assert m["expected_score_shift"]["mean"] == pytest.approx(0.0)  # +1 and -1
    assert m["abs_expected_score_shift"]["mean"] == pytest.approx(0.25)
    lo, hi = m["flip_rate"]["ci95"]
    assert lo <= 0.25 <= hi


def test_missing_partner_refused(tmp_path):
    _write(tmp_path, "gt450", "fold0__seed0", [0, 1, 2, 3])
    with pytest.raises(FileNotFoundError):
        load_pairs(tmp_path)

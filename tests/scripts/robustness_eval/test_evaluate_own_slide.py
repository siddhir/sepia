"""Own-slide retrieval: ranks per view and the slide-mean metrics."""

import numpy as np
import torch

from scripts.robustness_eval.evaluate_own_slide import (
    own_slide_ranks,
    view_metrics,
)


def _slide(a: list, b: list):
    """Rows: scan1 tiles then scan2 tiles in the same order."""
    emb = torch.tensor(a + b, dtype=torch.float32)
    n = len(a)
    is_scan2 = np.array([False] * n + [True] * n)
    partner = np.concatenate([np.arange(n, 2 * n), np.arange(n)])
    return emb, is_scan2, partner


def test_exact_pairs_rank_first():
    emb, b, p = _slide([[1, 0], [0, 1]], [[1, 0], [0, 1]])
    ranks = own_slide_ranks(emb, b, p)
    assert ranks["cross"].tolist() == [1, 1, 1, 1]
    assert ranks["global"].tolist() == [1, 1, 1, 1]


def test_same_scanner_neighbour_beats_shifted_partner_in_global_only():
    # Tile 0 under scan2 drifts towards tile 1's direction: the query
    # tile 0 (scan1) is closer to its scan1 neighbour than to it.
    emb, b, p = _slide([[1, 0], [0.9, 0.44]], [[0.6, 0.8], [0.9, 0.44]])
    ranks = own_slide_ranks(emb, b, p)
    assert ranks["global"][0] > ranks["cross"][0] >= 1
    # The neighbour is not in the cross pool of a scan1 query.
    assert ranks["cross"][0] == 2  # beaten by tile 1 under scan2 only


def test_view_metrics_mean_over_slides():
    ranks = np.array([1, 1, 2, 1])  # slide x: 2/2 at rank 1; slide y: 1/2
    metrics, per_slide = view_metrics(ranks, np.array(["x", "x", "y", "y"]))
    assert metrics["recall@1"] == 0.75 and metrics["recall@1_pooled"] == 0.75
    ranks = np.array([1, 1, 1, 2])
    metrics, _ = view_metrics(ranks, np.array(["x", "x", "x", "y"]))
    assert metrics["recall@1"] == 0.5  # (1 + 0) / 2 slides
    assert metrics["recall@1_pooled"] == 0.75
    assert metrics["n_slides"] == 2 and metrics["n_queries"] == 4

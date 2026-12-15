"""Threshold calibration takes the middle of the tied plateau, not the argmax.

Calibration is worth doing where a configured threshold is badly wrong,
but it is not free on a small validation split: there the F1-vs-threshold
curve is jagged, and a hard `argmax` over an 18-point grid will happily
select a one-point noise spike whose neighbours score materially worse.

Taking every threshold within `calibration_tolerance` of the best and
returning the tied member closest to the tied set's centroid (in grid-index
space) keeps the large wins (a genuinely better operating point moves the
whole plateau, not one grid point) while refusing to chase a single spike --
and, unlike a plain median over the tied grid *values*, always returns an
actual tied member. A bimodal curve can tie two disjoint clusters of grid
points; the median of their values can land between the clusters, on a
threshold that was never actually evaluated as tied for best.
"""

import numpy as np
import pytest

from sepia.tasks.point_detection import PointDetectionTask


def _task(grid, tolerance):
    """A real `PointDetectionTask` bound to the two attributes the
    selection reads.

    Deliberately calls `_select_threshold` -- the production method -- and
    not a local copy of its body, which would pass whatever production
    did.
    """
    task = PointDetectionTask.__new__(PointDetectionTask)
    task.calibration_grid = tuple(grid)
    task.calibration_tolerance = tolerance
    return task


GRID = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]


class TestPlateauSelection:
    def test_a_single_noise_spike_does_not_win_outright(self):
        """The spike at 0.05 beats its neighbours by 0.005 -- inside
        tolerance, so the broad plateau around 0.25-0.40 should decide.
        """
        f1 = [0.605, 0.50, 0.50, 0.55, 0.60, 0.60, 0.60, 0.60, 0.55, 0.50]

        chosen = _task(GRID, tolerance=0.01)._select_threshold(np.array(f1))

        # Tied set is the spike (index 0) plus the plateau (indices 4-7);
        # nearest-to-centroid lands inside the plateau (index 4, closest to
        # the tied set's mean index 4.4), so the lone spike cannot carry
        # the decision on its own -- and the result is an actual tied
        # member, unlike a plain median of the tied grid values.
        assert chosen == pytest.approx(0.25), (
            "argmax would have returned 0.05, the spike"
        )

    def test_a_real_optimum_still_wins(self):
        """A genuinely better operating point clears the tolerance band."""
        f1 = [0.20, 0.22, 0.25, 0.80, 0.30, 0.28, 0.25, 0.22, 0.20, 0.18]

        assert _task(GRID, tolerance=0.01)._select_threshold(
            np.array(f1)
        ) == pytest.approx(0.2)

    def test_returns_the_middle_of_a_flat_plateau(self):
        f1 = [0.1, 0.1, 0.6, 0.6, 0.6, 0.6, 0.6, 0.1, 0.1, 0.1]

        assert _task(GRID, tolerance=0.01)._select_threshold(
            np.array(f1)
        ) == pytest.approx(0.25)

    def test_zero_tolerance_reduces_to_exact_ties_only(self):
        f1 = [0.605, 0.50, 0.50, 0.55, 0.60, 0.60, 0.60, 0.60, 0.55, 0.50]

        assert _task(GRID, tolerance=0.0)._select_threshold(
            np.array(f1)
        ) == pytest.approx(0.05)

    def test_wider_tolerance_widens_the_plateau(self):
        """Asymmetric on purpose -- a curve symmetric about its peak has
        the same result at every tolerance, which tests nothing.
        """
        f1 = [0.20, 0.25, 0.30, 0.60, 0.59, 0.58, 0.57, 0.56, 0.30, 0.20]

        narrow = _task(GRID, tolerance=0.01)._select_threshold(
            np.array(f1)
        )  # ties: 0.20, 0.25
        wide = _task(GRID, tolerance=0.05)._select_threshold(
            np.array(f1)
        )  # ties: 0.20 .. 0.40

        # narrow's tied set {0.20, 0.25} is equidistant from its centroid
        # (index 3.5); the smaller-index tie-break picks 0.20 --
        # an actual tied member, where the median of the tied values
        # (0.225) is not.
        assert narrow == pytest.approx(0.2)
        assert wide == pytest.approx(0.3)
        assert wide > narrow

    def test_bimodal_curve_selects_an_actual_tied_member(self):
        """Two disjoint tied clusters (indices 0-1 and 8-9), nothing tied
        in between.

        A plain median of the tied grid values would average 0.1 (cluster
        A) and 0.45 (cluster B) into 0.275 -- a threshold that was never
        actually evaluated as tied for best, and isn't contiguous with
        either cluster. Nearest-to-centroid must instead land on a real
        tied member.
        """
        f1 = [0.8, 0.8, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.8, 0.8]
        tolerance = 0.01

        chosen = _task(GRID, tolerance=tolerance)._select_threshold(
            np.array(f1)
        )

        best = max(f1)
        tied_values = {
            grid_val
            for grid_val, score in zip(GRID, f1, strict=True)
            if score >= best - tolerance
        }
        assert chosen in tied_values, (
            f"{chosen} is not a member of the tied set {tied_values}"
        )
        # The tied set's centroid (mean index 4.5) is equidistant from
        # cluster A's index 1 and cluster B's index 8; the smaller-index
        # tie-break picks cluster A.
        assert chosen == pytest.approx(0.1)

    def test_all_equal_returns_a_central_tied_member(self):
        # Ten equal-F1 points: the centroid index (4.5) is equidistant
        # from indices 4 and 5, so the smaller-index tie-break picks 0.25
        # -- an actual grid/tied member, where the median of all ten grid
        # values (0.275) is not.
        assert _task(GRID, tolerance=0.01)._select_threshold(
            np.array([0.4] * 10)
        ) == pytest.approx(0.25)


class TestTaskWiring:
    def test_negative_tolerance_is_rejected(self):
        with pytest.raises(ValueError, match="calibration_tolerance must be"):
            PointDetectionTask(
                hit_radius_um=3.0,
                mpp=0.5,
                head_config={},
                calibration_tolerance=-0.1,
            )

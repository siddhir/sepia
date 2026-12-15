"""The official page's numbers come from `build_payload`, and this is where
its ranking rule is pinned: the ranked datasets are the trained ones and
the external test sets; per-dataset ranks among the models complete on
every ranked dataset (ties share the average rank), mean rank and rank sum
over the ranked datasets for those models only, rows ordered by mean rank
then by mean raw value (higher first), incomplete models listed after the
ranked ones with no rank, and the test across tasks behind the top group. The helpers are `leaderboard.ranking`'s
(`rank_complete_models`, `board_order`, `across_task_tests`), shared with
the site, which ranks the same columns, and the paper, which ranks the
trained datasets only.
"""

import hashlib
import json
import shutil

import pytest

from docs.leaderboard import build_page as bp
from docs.leaderboard.build_intervals import export
from docs.leaderboard.build_intervals import main as intervals_main


def _write_data(tmp_path, results, datasets, models):
    d = tmp_path / "data"
    d.mkdir()
    (d / "results.json").write_text(json.dumps(results))
    (d / "datasets.json").write_text(json.dumps(datasets))
    (d / "models.json").write_text(json.dumps(models))
    return d


def _ds(id_, task, order, external=False, source=None, mode="max"):
    return {
        "id": id_,
        "taskType": task,
        "groupOrder": order,
        "isExternal": external,
        "sourceDataset": source,
        "primaryMetricMode": mode,
    }


def _res(model, ds, value, metric="kappa"):
    return {
        "modelId": model,
        "datasetId": ds,
        "value": value,
        "primaryMetricName": metric,
    }


@pytest.fixture
def small_world(tmp_path, monkeypatch):
    """Three trained datasets, one external, three models: a, b complete on
    all four ranked columns; c missing d3. a and b TIE on rank sum, and on
    the external column too, so only the mean separates them.
    """
    datasets = [
        _ds("d1", "Tile classification", 1),
        _ds("d2", "Tile classification", 2),
        _ds("d3", "Segmentation", 3),
        _ds("ext", "Tile classification", 4, external=True, source="d1"),
    ]
    results = [
        _res("a", "d1", 0.9),
        _res("a", "d2", 0.5),
        _res("a", "d3", 0.7),
        _res("a", "ext", 0.1),
        _res("b", "d1", 0.8),
        _res("b", "d2", 0.6),
        _res("b", "d3", 0.7),  # ties a on d3
        _res("b", "ext", 0.1),  # ties a on ext
        _res("c", "d1", 0.95),
        _res("c", "d2", 0.4),  # no d3 -> incomplete
        _res("c", "ext", 0.2),
    ]
    models = [{"id": m, "accessTier": "public"} for m in ("a", "b", "c")]
    data_dir = _write_data(tmp_path, results, datasets, models)
    monkeypatch.setattr(bp, "CONTENT", tmp_path / "no-content")
    return bp.load_inputs(data_dir)


class TestRankingRule:
    def test_ties_share_the_average_rank(self, small_world):
        p = bp.build_payload(small_world, {})
        by = {m["id"]: m for m in p["models"]}
        # d3: a and b tie at 0.7 -> both rank 1.5; c has no value.
        assert by["a"]["ranks"]["d3"] == by["b"]["ranks"]["d3"] == 1.5
        assert by["c"]["ranks"]["d3"] is None

    def test_an_incomplete_model_moves_no_one_elses_rank(self, small_world):
        """Model c leads d1 but lacks d3. It must not push a and b down a
        place on d1 (or up on d2), since it is not ranked itself.
        """
        p = bp.build_payload(small_world, {})
        by = {m["id"]: m for m in p["models"]}
        assert {d: by["a"]["ranks"][d] for d in ("d1", "d2")} == {
            "d1": 1,
            "d2": 2,
        }
        assert {d: by["b"]["ranks"][d] for d in ("d1", "d2")} == {
            "d1": 2,
            "d2": 1,
        }
        # No rank anywhere for the incomplete model, not even where it has
        # a value.
        assert set(by["c"]["ranks"].values()) == {None}
        assert by["c"]["composite"] is None

    def test_mean_rank_and_composite_are_the_shared_helpers(self, small_world):
        import pandas as pd

        from leaderboard.ranking import rank_complete_models

        p = bp.build_payload(small_world, {})
        pivot = pd.DataFrame(
            {"d1": [0.9, 0.8, 0.95], "d2": [0.5, 0.6, 0.4]},
            index=["a", "b", "c"],
        )
        pivot["d3"] = [0.7, 0.7, float("nan")]
        pivot["ext"] = [0.1, 0.1, 0.2]
        board = rank_complete_models(
            pivot,
            pd.Series({"d1": "max", "d2": "max", "d3": "max", "ext": "max"}),
        )
        for m in p["models"]:
            if m["complete"]:
                assert m["avg_rank"] == pytest.approx(
                    board.average_rank[m["id"]], abs=0.005
                )
                assert m["composite"] == pytest.approx(
                    board.composite[m["id"]], abs=1e-4
                )
            else:
                assert m["id"] not in board.complete

    def test_rank_sum_then_mean_orders_the_complete_rows(self, small_world):
        p = bp.build_payload(small_world, {})
        by = {m["id"]: m for m in p["models"]}
        # Among a and b: d1 a 1, b 2 ; d2 b 1, a 2 ; d3 and ext 1.5 each
        # -> a = 6, b = 6 (tie)
        assert by["a"]["rank_sum"] == by["b"]["rank_sum"] == 6
        assert by["a"]["mean"] == pytest.approx(0.55) and by["b"][
            "mean"
        ] == pytest.approx(0.55)
        # mean ties too here -> id breaks it; make a's mean higher and re-check below
        assert [m["id"] for m in p["models"]][:2] == ["a", "b"]

    def test_mean_breaks_a_rank_sum_tie(self, small_world):
        # lift b's d3 to be strictly best: ranks d3 -> b 1, a 2 ; sums a=6, b=5 -> b first outright.
        # Instead test the pure tie-break: same ranks, different means.
        for row in small_world["results"]:
            if row["modelId"] == "b" and row["datasetId"] == "d1":
                row["value"] = (
                    0.85  # still rank 2 on d1 (behind a's .9) but a higher mean
                )
        p = bp.build_payload(small_world, {})
        by = {m["id"]: m for m in p["models"]}
        assert by["a"]["rank_sum"] == by["b"]["rank_sum"]
        assert by["b"]["mean"] > by["a"]["mean"]
        assert [m["id"] for m in p["models"]][:2] == ["b", "a"]

    def test_incomplete_models_are_unranked_and_listed_last(self, small_world):
        p = bp.build_payload(small_world, {})
        c = next(m for m in p["models"] if m["id"] == "c")
        assert c["rank"] is None and c["rank_sum"] is None and c["mean"] is None
        assert c["coverage"] == 3 and not c["complete"]
        assert p["models"][-1]["id"] == "c"
        assert p["meta"]["n_ranked"] == 2 and p["meta"]["n_models"] == 3

    def test_average_rank_is_rank_sum_over_ranked_count(self, small_world):
        p = bp.build_payload(small_world, {})
        a = next(m for m in p["models"] if m["id"] == "a")
        # Four ranked datasets: three trained and the external one.
        assert a["avg_rank"] == pytest.approx(
            a["rank_sum"] / p["meta"]["n_ranked_datasets"], abs=0.005
        )
        assert (
            next(m for m in p["models"] if m["id"] == "c")["avg_rank"] is None
        )
        tile = next(t for t in p["by_task"] if t["title"] == "Tile-level tasks")
        assert all(
            e["avg_rank"] == pytest.approx(e["rank_sum"] / 3, abs=0.005)
            for e in tile["ranked"]
        )

    def test_columns_are_grouped_by_task_with_externals_inside_their_group(
        self, small_world
    ):
        p = bp.build_payload(small_world, {})
        groups = {g["title"]: g["cols"] for g in p["col_groups"]}
        assert groups["Tile-level tasks"] == [
            "d1",
            "d2",
            "ext",
        ]  # ext re-scores d1
        assert groups["Semantic segmentation"] == ["d3"]
        # group order follows TASK_GROUPS: semantic segmentation precedes tile-level
        assert p["cols"] == ["d3", "d1", "d2", "ext"]

    def test_an_external_column_is_ranked_with_the_trained_ones(
        self, small_world
    ):
        p = bp.build_payload(small_world, {})
        assert p["external"] == ["ext"] and "ext" not in p["trained"]
        by = {m["id"]: m for m in p["models"]}
        # a and b tie on ext at 0.1: each takes the average of ranks 1 and 2.
        assert by["a"]["ranks"]["ext"] == by["b"]["ranks"]["ext"] == 1.5
        assert p["meta"]["n_ranked_datasets"] == 4
        # The rank sum counts the external column with the trained ones.
        assert by["a"]["rank_sum"] == sum(
            by["a"]["ranks"][d] for d in p["trained"] + p["external"]
        )
        assert by["a"]["vals"]["ext"] == 0.1

    def test_min_mode_dataset_ranks_lowest_first(self, tmp_path, monkeypatch):
        datasets = [_ds("loss_ds", "Tile regression", 1, mode="min")]
        results = [
            _res("a", "loss_ds", 0.2, "mae"),
            _res("b", "loss_ds", 0.1, "mae"),
        ]
        models = [{"id": m, "accessTier": "public"} for m in "ab"]
        inp = bp.load_inputs(_write_data(tmp_path, results, datasets, models))
        monkeypatch.setattr(bp, "CONTENT", tmp_path / "none")
        p = bp.build_payload(inp, {})
        assert [m["id"] for m in p["models"]] == ["b", "a"]


#: Four models on eight trained datasets: a leads; b and c trade places
#: with it; d is last on every dataset, by gaps that are all distinct (so
#: the signed-rank p is exact, not a tie-corrected permutation).
EIGHT = {
    "a": [0.90, 0.80, 0.85, 0.70, 0.75, 0.90, 0.60, 0.80],
    "b": [0.88, 0.82, 0.84, 0.72, 0.74, 0.91, 0.58, 0.79],
    "c": [0.85, 0.79, 0.86, 0.69, 0.70, 0.89, 0.61, 0.78],
    "d": [0.50, 0.51, 0.52, 0.53, 0.54, 0.55, 0.56, 0.57],
}


@pytest.fixture
def eight_world(tmp_path, monkeypatch):
    datasets = [_ds(f"t{i}", "Tile classification", i) for i in range(8)]
    results = [
        _res(m, f"t{i}", v) for m, vs in EIGHT.items() for i, v in enumerate(vs)
    ]
    models = [{"id": m, "accessTier": "public"} for m in EIGHT]
    data_dir = _write_data(tmp_path, results, datasets, models)
    monkeypatch.setattr(bp, "CONTENT", tmp_path / "no-content")
    return bp.load_inputs(data_dir)


class TestMeanRankAndTopGroup:
    """The board is ordered by
    mean rank, and carries the test across tasks of `leaderboard.ranking.
    across_task_tests` (Friedman, then Wilcoxon against the leader with
    Holm).
    """

    def test_the_payload_is_the_shared_test_across_tasks(self, eight_world):
        import pandas as pd
        from scipy import stats

        from leaderboard.ranking import (
            across_task_tests,
            board_order,
            rank_complete_models,
        )

        p = bp.build_payload(eight_world, {})

        pivot = pd.DataFrame(EIGHT, index=[f"t{i}" for i in range(8)]).T
        modes = pd.Series(dict.fromkeys(pivot.columns, "max"))
        order = board_order(pivot, rank_complete_models(pivot, modes))
        ref = across_task_tests(pivot.loc[order], modes, order)
        a = p["across_tasks"]
        assert [m["id"] for m in p["models"]] == order == ["a", "b", "c", "d"]
        assert a["leader"] == "a" and a["top_group"] == ["a", "b", "c"]
        assert a["friedman_rejects"] is True
        assert (a["n_models"], a["n_columns"], a["friedman_df"]) == (4, 8, 3)
        assert a["friedman_statistic"] == pytest.approx(
            stats.friedmanchisquare(*EIGHT.values()).statistic
        )
        assert a["friedman_p"] == pytest.approx(ref.friedman_p)
        by = {m["id"]: m for m in p["models"]}
        # d is behind a on all eight datasets: exact p = 2 / 2^8, Holm x 3.
        assert by["d"]["vs_leader"] == {
            "better": 8,
            "worse": 0,
            "ties": 0,
            "statistic": 0.0,
            "p": pytest.approx(2 / 256),
            "p_holm": pytest.approx(3 * 2 / 256),
            "p_method": "exact",
        }
        assert by["d"]["top_group"] is False and by["b"]["top_group"] is True
        assert by["a"]["vs_leader"] is None and by["a"]["top_group"] is True
        # Rounded to two decimals for the page.
        assert [m["avg_rank"] for m in p["models"]] == pytest.approx(
            [13 / 8, 15 / 8, 20 / 8, 4.0], abs=0.006
        )

    def test_an_unranked_model_is_outside_the_test(self, small_world):
        p = bp.build_payload(small_world, {})
        c = next(m for m in p["models"] if m["id"] == "c")
        assert c["top_group"] is None and c["vs_leader"] is None
        # Two ranked models: no Friedman test, one comparison.
        a = p["across_tasks"]
        assert a["n_models"] == 2 and a["friedman_p"] is None
        assert a["friedman_rejects"] is None
        assert a["top_group"] == ["a", "b"]

    def test_when_friedman_does_not_reject_no_model_is_separated(
        self, tmp_path, monkeypatch
    ):
        from tests.leaderboard.test_ranking import GATED

        datasets = [_ds(f"t{i}", "Tile classification", i) for i in range(10)]
        results = [
            _res(m, f"t{i}", v)
            for m, vs in GATED.items()
            for i, v in enumerate(vs)
        ]
        models = [{"id": m, "accessTier": "public"} for m in GATED]
        inp = bp.load_inputs(_write_data(tmp_path, results, datasets, models))
        monkeypatch.setattr(bp, "CONTENT", tmp_path / "none")

        p = bp.build_payload(inp, {})

        a = p["across_tasks"]
        assert a["friedman_rejects"] is False
        assert a["friedman_p"] == pytest.approx(0.2405, abs=1e-4)
        assert sorted(a["top_group"]) == sorted(GATED)
        by = {m["id"]: m for m in p["models"]}
        assert all(m["top_group"] for m in p["models"])
        # The comparison that Holm alone would have read is still there.
        assert by["m1"]["vs_leader"]["p_holm"] == pytest.approx(10 / 1024)

    def test_one_ranked_model_has_no_test(self, tmp_path, monkeypatch):
        datasets = [_ds("d1", "Tile classification", 1)]
        results = [_res("a", "d1", 0.9)]
        models = [{"id": "a", "accessTier": "public"}]
        inp = bp.load_inputs(_write_data(tmp_path, results, datasets, models))
        monkeypatch.setattr(bp, "CONTENT", tmp_path / "none")
        p = bp.build_payload(inp, {})
        assert p["across_tasks"] is None
        assert p["models"][0]["top_group"] is None
        assert "NaN" not in bp.render(p)


class TestByTask:
    def test_partial_models_sit_last_with_no_summary(self, small_world):
        p = bp.build_payload(small_world, {})
        tile = next(t for t in p["by_task"] if t["title"] == "Tile-level tasks")
        assert tile["trained"] == ["d1", "d2"] and tile["external"] == ["ext"]
        # every model has d1 and d2 -> all three ranked here, even c
        assert {e["id"] for e in tile["ranked"]} == {"a", "b", "c"} and tile[
            "partial"
        ] == []
        seg = next(
            t for t in p["by_task"] if t["title"] == "Semantic segmentation"
        )
        assert {e["id"] for e in seg["ranked"]} == {"a", "b"} and seg[
            "partial"
        ] == ["c"]


class TestRobustness:
    def test_four_metric_rows_sort_by_display_rank_and_slope_uses_ranked_only(
        self, small_world
    ):
        rob = {
            "a": {
                "gt450_qwk": 0.7,
                "at2_qwk": 0.6,
                "agreement_qwk": 0.9,
                "global_r1": 0.2,
                "gt450_qwk_rank": 1.0,
                "at2_qwk_rank": 2.0,
                "agreement_qwk_rank": 1.0,
                "global_r1_rank": 2.0,
                "mean_rank": 1.5,
                "display_rank": 2,
            },
            "b": {
                "gt450_qwk": 0.6,
                "at2_qwk": 0.7,
                "agreement_qwk": 0.8,
                "global_r1": 0.1,
                "gt450_qwk_rank": 2.0,
                "at2_qwk_rank": 1.0,
                "agreement_qwk_rank": 2.0,
                "global_r1_rank": 3.0,
                "mean_rank": 2.0,
                "display_rank": 3,
            },
            "c": {
                "gt450_qwk": 0.8,
                "at2_qwk": 0.8,
                "agreement_qwk": 0.9,
                "global_r1": 0.3,
                "gt450_qwk_rank": 1.0,
                "at2_qwk_rank": 1.0,
                "agreement_qwk_rank": 1.0,
                "global_r1_rank": 1.0,
                "mean_rank": 1.0,
                "display_rank": 1,
            },
        }
        p = bp.build_payload(small_world, rob)
        assert [r["id"] for r in p["robustness"]] == ["c", "a", "b"]
        assert [r["global_r1_rank"] for r in p["robustness"]] == [1, 2, 3]
        assert {s["id"] for s in p["slope"]} == {"a", "b"}
        assert [r["mean_rank"] for r in p["robustness"]] == [1.0, 1.5, 2.0]


class TestDenominators:
    """Every count the page prints over the ranked columns divides by the
    number of ranked columns: a "19/17" chip, external columns counted in
    the numerator and not in the denominator, is the bug pinned here.
    """

    def test_coverage_and_pairs_count_the_ranked_columns(self, small_world):
        p = bp.build_payload(small_world, {})
        m = p["meta"]
        n = m["n_ranked_datasets"]
        assert n == len(p["trained"]) + len(p["external"]) == 4
        assert m["n_pairs_total"] == m["n_models"] * n
        assert all(r["coverage"] == n for r in p["models"] if r["complete"])
        # c has d1, d2 and ext: three of the four ranked columns.
        c = next(r for r in p["models"] if r["id"] == "c")
        assert c["coverage"] == 3 and not c["complete"]


class TestRender:
    def test_render_fills_every_token_and_inlines_the_payload(
        self, small_world
    ):
        p = bp.build_payload(small_world, {})
        html = bp.render(p)
        assert "{{" not in html and "__PAYLOAD__" not in html
        assert (
            '"n_ranked": 2' in html
            and "<title>IHC public benchmark</title>" in html
        )

    def test_every_element_the_script_looks_up_is_in_the_template(self):
        # A renderer whose element is gone throws inside `safe` and leaves
        # its section blank with no visible error: the significance table
        # stayed empty after its paragraph lost the `acrossAlpha` span.
        # `ROOT.` lookups only: `sepia-board` is the documentation's host
        # element (docs/hooks.py), absent when the page is opened alone.
        import re

        html = bp.TEMPLATE.read_text()
        wanted = set(re.findall(r"ROOT\.getElementById\('([\w-]+)'\)", html))
        present = set(re.findall(r'\bid="([\w-]+)"', html))
        assert wanted, "no lookups found: the pattern is stale"
        assert not wanted - present, sorted(wanted - present)


class TestDocsAssets:
    """The page shares the documentation's fonts and logo (docs/assets/,
    the logo as its icon), which it reaches relative to itself; the
    single-file build inlines them.
    """

    def test_the_single_file_build_inlines_them(self, small_world):
        html = bp.embed_docs_assets(
            bp.render(bp.build_payload(small_world, {}))
        )
        head = html.partition('<script id="payload"')[0]
        assert "../assets/" not in head
        assert 'url("data:font/woff2;base64,' in head
        assert 'href="data:image/png;base64,' in head

    def test_the_payload_is_left_alone(self):
        html = (
            '<img src="../assets/logo.png">'
            '<script id="payload">"../assets/logo.png"</script>'
        )
        out = bp.embed_docs_assets(html)
        assert out.endswith(
            '<script id="payload">"../assets/logo.png"</script>'
        )
        assert out.startswith('<img src="data:image/png;base64,')

    def test_a_missing_asset_stops_the_build(self, tmp_path):
        with pytest.raises(SystemExit, match="missing asset"):
            bp.embed_docs_assets('<img src="../assets/nope.svg">', tmp_path)


def test_report_percentiles_follow_the_matching_benchmark_score(tmp_path):
    # A report also carries a t-based interval; the page shows the percentiles.
    data = _write_data(
        tmp_path,
        [{**_res("a", "d", 0.75), "runTimestamp": "run-1"}],
        [_ds("d", "Segmentation", 0)],
        [{"id": "a"}],
    )
    report = {
        "column": "d",
        "metric": "kappa",
        "unit": "case",
        "n_units": 5,
        "unit_verified": False,
        "n_boot": 2000,
        "seed": 0,
        "reproduces_stored_values": True,
        "input_options": {
            k: False
            for k in (
                "allow_incomplete",
                "allow_unattributed",
                "allow_old_protocol",
                "skip_missing",
            )
        },
        "warnings": ["Undefined draws omitted."],
        "models": {
            "a": {
                "value": 0.75,
                "run_timestamp": "run-1",
                "recomputed_value": 0.75,
                "n_undefined": 150,
                "ci_low": -0.01,
                "ci_high": 1.05,
                "ci_low_percentile": 0.62,
                "ci_high_percentile": 0.89,
                "n_replicates": 1850,
            }
        },
    }
    content = json.dumps(report).encode()
    index = {
        "complete": True,
        "settings": {"seed": 0, "n_boot": 2000},
        "columns": {
            "d": {
                "status": "reported",
                "runs": {"a": "run-1"},
                "n_models": 1,
                "report_sha256": hashlib.sha256(content).hexdigest(),
            }
        },
    }
    (tmp_path / "d.json").write_bytes(content + b" ")
    (tmp_path / "index.json").write_text(json.dumps(index))
    with pytest.raises(ValueError, match="report checksum"):
        export(data, [tmp_path])
    (tmp_path / "d.json").write_bytes(content)
    export(data, [tmp_path])
    page = bp.load_inputs(data)
    assert page["intervals"]["a"]["d"] == (0.62, 0.89, 1850)
    assert page["units"]["d"] == {
        "name": "case",
        "count": 5,
        "verified": False,
        "undefined": True,
        "draws": 2000,
    }

    # Publishing a new score before a new report must suppress the stale bounds.
    (data / "results.json").write_text(json.dumps([_res("a", "d", 0.76)]))
    assert bp.load_inputs(data)["intervals"] == {}
    with pytest.raises(ValueError, match="disagrees with leaderboard"):
        export(data, [tmp_path])

    # An identical point estimate from a different fitted run has no matching CI.
    (data / "results.json").write_text(
        json.dumps([{**_res("a", "d", 0.75), "runTimestamp": "run-2"}])
    )
    assert bp.load_inputs(data)["intervals"] == {}
    with pytest.raises(ValueError, match="different run"):
        export(data, [tmp_path])

    export(data, [tmp_path], allow_missing=True)
    assert bp.load_inputs(data)["intervals"] == {}

    # Every displayed score needs a matching interval.
    (data / "results.json").write_text(
        json.dumps([
            {**_res("a", "d", 0.75), "runTimestamp": "run-1"},
            {**_res("b", "d", 0.80), "runTimestamp": "run-3"},
        ])
    )
    with pytest.raises(ValueError, match="Missing intervals"):
        export(data, [tmp_path])


def test_merging_bootstrap_columns_requires_all_other_intervals(tmp_path):
    data = _write_data(
        tmp_path,
        [
            {**_res("a", "adel", 0.75), "runTimestamp": "h100-run"},
            {**_res("a", "other", 0.80), "runTimestamp": "other-run"},
        ],
        [],
        [{"id": "a"}],
    )
    report = {
        "column": "adel",
        "metric": "kappa",
        "unit": "slide",
        "unit_verified": False,
        "n_units": 10,
        "n_boot": 2000,
        "seed": 0,
        "reproduces_stored_values": True,
        "input_options": {
            key: False
            for key in (
                "allow_incomplete",
                "allow_unattributed",
                "allow_old_protocol",
                "skip_missing",
            )
        },
        "models": {
            "a": {
                "value": 0.75,
                "recomputed_value": 0.75,
                "run_timestamp": "h100-run",
                "n_replicates": 2000,
                "n_undefined": 0,
                "ci_low_percentile": 0.60,
                "ci_high_percentile": 0.86,
            }
        },
    }
    content = json.dumps(report).encode()
    (tmp_path / "adel.json").write_bytes(content)
    (tmp_path / "index.json").write_text(
        json.dumps({
            "complete": True,
            "settings": {"seed": 0, "n_boot": 2000},
            "columns": {
                "adel": {
                    "status": "reported",
                    "runs": {"a": "h100-run"},
                    "n_models": 1,
                    "report_sha256": hashlib.sha256(content).hexdigest(),
                }
            },
        })
    )
    old = (
        "dataset,model,metric,score,low,high,unit,n_units,unit_verified,"
        "draws,defined_draws,run_timestamp\n"
        "other,a,kappa,0.8,0.7,0.9,case,4,1,2000,2000,other-run\n"
    )
    (data / "test_intervals.csv").write_text(old)

    export(data, [tmp_path], merge_existing=True)

    rows = (data / "test_intervals.csv").read_text().splitlines()
    assert len(rows) == 3
    assert "other,a,kappa,0.8,0.7,0.9,case,4,1,2000,2000,other-run" in rows
    assert "adel,a,kappa,0.75,0.6,0.86,slide,10,0,2000,2000,h100-run" in rows

    (data / "test_intervals.csv").write_text(rows[0] + "\n")
    with pytest.raises(ValueError, match="Missing intervals"):
        export(data, [tmp_path], merge_existing=True)


def test_checkout_board_has_a_matching_interval_for_every_cell(tmp_path):
    from docs.leaderboard.build_data import (
        REPO_ROOT,
        build_leaderboard_data,
        to_frontend_json,
    )
    from leaderboard.models import MODELS

    # A registered model without committed results is absent from the page.
    models = {
        m for m in MODELS if (REPO_ROOT / "data/out/results/adel" / m).is_dir()
    }
    data = build_leaderboard_data(REPO_ROOT, None)
    for name, payload in to_frontend_json(data).items():
        (tmp_path / f"{name}.json").write_text(json.dumps(payload))
    shutil.copy(
        REPO_ROOT / "docs/leaderboard/data/test_intervals.csv",
        tmp_path / "test_intervals.csv",
    )

    page = bp.load_inputs(tmp_path)
    assert len(page["results"]) == 484
    assert sum(len(values) for values in page["intervals"].values()) == 484
    assert {r["modelId"] for r in page["results"]} == models
    rows = {(r["datasetId"], r["modelId"]): r for r in page["results"]}
    assert all(
        rows[(dataset, model)]["sourceFile"]
        == f"data/out/results/adel/{model}/final_results.json"
        for dataset in ("adel", "her2match")
        for model in models
    )


def test_checked_interval_inputs_recreate_the_committed_484_row_csv(tmp_path):
    from docs.leaderboard.build_data import REPO_ROOT

    data = tmp_path / "data"
    data.mkdir()
    (data / "results.json").write_bytes(
        (REPO_ROOT / "docs/leaderboard/data/results.json").read_bytes()
    )
    export(
        data,
        [
            REPO_ROOT
            / "docs/leaderboard/data/bootstrap-her2-scanner-2026-12-08",
            REPO_ROOT
            / "docs/leaderboard/data/bootstrap-adel-her2match-h100-2026-12-08",
        ],
        interval_ledger=REPO_ROOT
        / "docs/leaderboard/data/interval-ledger-2026-11-30/intervals.csv",
    )

    rebuilt = (data / "test_intervals.csv").read_bytes()
    committed = (
        REPO_ROOT / "docs/leaderboard/data/test_intervals.csv"
    ).read_bytes()
    assert rebuilt == committed
    assert len(rebuilt.decode().splitlines()) == 485
    before_mtime = (data / "test_intervals.csv").stat().st_mtime_ns
    report_dirs = [
        REPO_ROOT / "docs/leaderboard/data/bootstrap-her2-scanner-2026-12-08",
        REPO_ROOT
        / "docs/leaderboard/data/bootstrap-adel-her2match-h100-2026-12-08",
    ]
    ledger = (
        REPO_ROOT
        / "docs/leaderboard/data/interval-ledger-2026-11-30/intervals.csv"
    )
    args = [
        "--check",
        "--data-dir",
        str(data),
        *map(str, report_dirs),
        "--interval-ledger",
        str(ledger),
    ]
    intervals_main(args)
    assert (data / "test_intervals.csv").read_bytes() == committed
    assert (data / "test_intervals.csv").stat().st_mtime_ns == before_mtime

    changed = committed + b"\n"
    (data / "test_intervals.csv").write_bytes(changed)
    with pytest.raises(ValueError, match="does not match"):
        intervals_main(args)
    assert (data / "test_intervals.csv").read_bytes() == changed

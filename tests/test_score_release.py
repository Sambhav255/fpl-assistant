"""Reproduce public metrics without a network connection."""

import json
import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
release = runpy.run_path(str(ROOT / "scripts/research/score_release.py"))


def test_reproduce_all_gw14_scores():
    saved = json.loads((ROOT / "docs/evaluation/gw14-results.json").read_bytes())
    _, groups = release["forecasts"]()
    actual = {int(k): v for k, v in saved["points_by_id"].items()}
    report = release["score"](groups, actual)
    assert report == {k: saved[k] for k in report}
    assert report["forecast_n"] == report["scored_n"] == 677
    assert report["outside_forecast_ids"] == [678, 679]
    assert len(report["groups"]["release"]["models"]) == 10


def test_missing_records_are_not_zeroes():
    groups = {"release": {"models": {"official": {1: 1, 2: 3, 3: 10}}}}
    result = release["score"](groups, {1: -1, 2: 4, 4: 0})
    assert result["missing_outcome_ids"] == [3]
    assert result["outside_forecast_ids"] == [4]
    assert result["scored_n"] == 2
    assert result["groups"]["release"]["models"]["official"] == {
        "mae": 1.5,
        "rmse": pytest.approx(2.5**0.5),
        "bias_forecast_minus_actual": 0.5,
    }


def test_final_status_schedule_and_points_reconcile():
    catalogue = {
        "players": [
            {"player_id": 1, "club": 3, "opponents": [{"fixture_id": 42, "venue": "H"}]}
        ]
    }
    event = {
        "id": 14,
        "deadline_time": release["DEADLINE"],
        "finished": True,
        "data_checked": True,
    }
    fixture = {"id": 42, "event": 14, "team_h": 3, "finished": True}
    row = {
        "id": 1,
        "stats": {"total_points": 2, "minutes": 90},
        "explain": [{"fixture": 42, "stats": [{"points": 2}]}],
    }
    args = (catalogue, {"events": [event]}, [fixture], {"elements": [row]})
    assert release["outcomes"](*args) == {1: 2}
    for obj, key, value in [
        (event, "data_checked", False),
        (event, "deadline_time", "2025-12-05T11:00:00Z"),
        (fixture, "finished", False),
        (fixture, "team_h", 9),
        (row["stats"], "total_points", 1),
    ]:
        original = obj[key]
        obj[key] = value
        with pytest.raises(ValueError):
            release["outcomes"](*args)
        obj[key] = original

"""Chronology, offline readback and overwrite guards for public releases."""

import csv
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path

import pandas as pd
import pytest
from fpl_app.agent.frozen import load_frozen

ROOT = Path(__file__).resolve().parents[1]


def module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


early = module(ROOT / "scripts/research/early_points.py")
release = module(ROOT / "scripts/release_forecasts.py")


def test_issue_and_retain():
    with pytest.raises(FileExistsError):
        release.release(16, ROOT / "docs")
    events = [
        {
            "id": n,
            "is_next": n == 16,
            "deadline_time": "2026-08-01T00:00:00Z"
            if n == 1
            else "2099-01-01T00:00:00Z",
            "finished": n < 16,
            "data_checked": n < 16,
        }
        for n in range(1, 18)
    ]
    boot = {"events": events, "teams": [{"id": i} for i in range(1, 21)]}
    fx = [
        {
            "event": n,
            "team_h": i,
            "team_a": i + 1,
            "finished": n < 16,
            "started": n < 16,
        }
        for n in range(1, 18)
        for i in range(1, 21, 2)
    ]
    release.validate_origin(boot, 16)
    early.validate_calendar(boot, fx, 17)
    with pytest.raises(ValueError):
        release.validate_origin(boot, 17)
    with pytest.raises(ValueError):
        early.validate_calendar(boot, fx[:-1], 17)
    events[14]["data_checked"] = False
    with pytest.raises(ValueError):
        release.validate_origin(boot, 16)
    with pytest.raises(ValueError):
        early.validate_calendar(boot, fx, 17)


def test_early_excludes_intervening_results():
    history = pd.DataFrame(
        [
            {"event": n, "id": k, **{c: n * k for c in early.STATS}}
            for n in range(1, 13)
            for k in (1, 2)
        ]
    )
    X = early.panel(history, 12)
    assert X.loc[1, "last_minutes"] == 10 and X.loc[1, "four_minutes"] == 8.5
    history.loc[history.event >= 11, "minutes"] = 900
    pd.testing.assert_frame_equal(X, early.panel(history, 12))
    with pytest.raises(ValueError):
        early.panel(history[history.event != 7], 12)
    with pytest.raises(ValueError):
        early.panel(pd.concat([history, history]), 12)


def test_early_receipt():
    root = ROOT / "docs/evaluation/gw17-early"
    info = json.loads((root / "receipt.json").read_text())
    protocol = info["protocol"]
    assert (
        info["event"] == 17
        and protocol["last_final"] == max(protocol["training_targets"]) == 15
    )
    assert info["published_at"] < info["origin_deadline"] < info["deadline"]
    assert len(protocol["history"]) == 15
    assert all(r["available_at"] <= info["published_at"] for r in protocol["history"])
    assert (
        hashlib.sha256((root / "forecast.csv").read_bytes()).hexdigest()
        == protocol["csv_sha256"]
    )
    assert (
        hashlib.sha256(Path(early.__file__).read_bytes()).hexdigest()
        == protocol["script_sha256"]
    )
    players, _, _ = load_frozen(ROOT / "docs/forecasts/gw16")
    with (root / "forecast.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 683
    assert {int(r["player_id"]) for r in rows} == {
        p["player_id"] for p in players["players"]
    }
    assert all(
        float(x["early_cat"]) >= float(y["early_cat"])
        for x, y in itertools.pairwise(rows)
    )

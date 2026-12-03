import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

from fpl_app.agent.cli import Squad, run, uploaded
from fpl_app.agent.models import features, predict
from fpl_app.providers import demo
from fpl_app.storage import Store


def test_uploaded_squad_runs_real_fits_and_preserves_unknown_finances(tmp_path):
    store = Store("sqlite:///:memory:")
    state = demo(store)
    ids = [p.player_id for p in state.picks]
    path = tmp_path / "team.json"
    path.write_text(json.dumps({"player_ids": ids, "season": state.season, "gameweek": 8}))
    report = run(Namespace(demo=True, squad=path, team=None, model="extra_trees", freeze=False))
    assert report["transfer_analysis"] is False
    assert report["plan"]["actions"] == []
    assert "bank_units" in report["missing"]
    assert len(report["lineups"]) == 10
    assert set(report["plan"]["lineup"]["starters"]) == set(
        report["lineups"]["extra_trees"]["starters"]
    )
    for player in report["players"]:
        points = player["points"]
        learned = [v for k, v in points.items() if k not in {"equal_mean", "official", "baseline"}]
        assert len(learned) == 7
        assert np.mean(learned) == pytest.approx(points["equal_mean"], abs=0.001)


def test_stale_gameweek_and_invalid_selling_price_rejected():
    store = Store("sqlite:///:memory:")
    state = demo(store)
    data = store.get("dataset", state.snapshot_id)
    squad = Squad(season=state.season, gameweek=7, player_ids=[p.player_id for p in state.picks])
    with pytest.raises(ValueError, match="current season and gameweek"):
        uploaded(squad, data)
    squad.gameweek = 8
    squad.selling_prices[str(squad.player_ids[0])] = 999
    with pytest.raises(ValueError, match="market range"):
        uploaded(squad, data)


def test_released_ridges_reproduce_frozen_real_player():
    # Public GW13 pre-deadline feature vector. Independent reference is the historical CSV.
    from fpl_app.agent.models import FEATURES

    fixture = json.loads((Path(__file__).with_name("agent_golden.json")).read_text())
    assert len(FEATURES) == 13
    result = predict(features([fixture["element"]], 13))
    for name in ("calibrated", "enriched"):
        assert result[name][0] == pytest.approx(fixture[name], abs=1e-9)
